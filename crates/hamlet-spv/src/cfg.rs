//! Control-flow analysis for the structured lowering (`m7_3d_perf_opt_spec.md` section 1.4).
//!
//! Each IR module is classified from its block graph (successors = `branch_target` and
//! `fallthrough`), using the reverse post-order from the entry block, dominators and back
//! edges:
//!
//! * **A** single block: the straight-line fast path.
//! * **B** acyclic: a guarded chain in topological order, no loop and no `OpSwitch`.
//! * **C** reducible loops: natural loops (one per header) nest as `OpLoopMerge` constructs.
//! * **D** irreducible (a retreating edge whose target does not dominate its source): the
//!   `OpSwitch` state machine.
//!
//! [`analyze`] returns the region tree the emitter walks: the function's nodes in topological
//! order of the graph in which every loop is collapsed into one node, each loop with its own
//! body ordered the same way without its back edges. Every edge between nodes of one region
//! then goes forward in that order, and every edge that leaves a loop goes to a node after the
//! loop in an enclosing region, so a single `next` block variable plus `next == k` guards route
//! every transition.

use hamlet_ir::BasicBlock;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Shape class of a module's control-flow graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CfgClass {
    /// A: one basic block.
    Single,
    /// B: several blocks, no cycle.
    Acyclic,
    /// C: reducible natural loops.
    Loops,
    /// D: irreducible (lowered with the `OpSwitch` state machine).
    Irreducible,
}

impl CfgClass {
    pub fn letter(self) -> char {
        match self {
            CfgClass::Single => 'A',
            CfgClass::Acyclic => 'B',
            CfgClass::Loops => 'C',
            CfgClass::Irreducible => 'D',
        }
    }
}

/// One node of a region: a block, or a natural loop with its ordered body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    Block(u32),
    Loop { header: u32, body: Vec<Node> },
}

/// Result of [`analyze`]. `root` is empty for [`CfgClass::Irreducible`].
#[derive(Debug, Clone)]
pub struct Structure {
    pub class: CfgClass,
    pub root: Vec<Node>,
    /// Natural loops (distinct headers).
    pub loops: usize,
    /// Deepest loop nesting (0 = no loop).
    pub max_depth: usize,
}

fn successors(b: &BasicBlock, n: usize) -> Vec<usize> {
    let mut s = Vec::with_capacity(2);
    for t in [b.branch_target, b.fallthrough].into_iter().flatten() {
        let t = t as usize;
        if t < n && !s.contains(&t) {
            s.push(t);
        }
    }
    s
}

/// Classify `blocks` and build the region tree.
pub fn analyze(blocks: &[BasicBlock]) -> Structure {
    let n = blocks.len();
    let irreducible = Structure { class: CfgClass::Irreducible, root: Vec::new(), loops: 0, max_depth: 0 };
    if n == 0 {
        return irreducible;
    }
    if n == 1 {
        return Structure { class: CfgClass::Single, root: vec![Node::Block(0)], loops: 0, max_depth: 0 };
    }
    let succ: Vec<Vec<usize>> = blocks.iter().map(|b| successors(b, n)).collect();

    // Reverse post-order from block 0 (iterative DFS).
    const UNSEEN: usize = usize::MAX;
    let mut post = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        if let Some(&s) = succ[b].get(i) {
            top.1 += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    let rpo_list: Vec<usize> = post.iter().rev().copied().collect();
    let mut rpo = vec![UNSEEN; n];
    for (i, &b) in rpo_list.iter().enumerate() {
        rpo[b] = i;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &rpo_list {
        for &s in &succ[b] {
            preds[s].push(b);
        }
    }

    // Dominators (Cooper, Harvey, Kennedy), indices are RPO positions.
    let m = rpo_list.len();
    let mut idom = vec![UNSEEN; m];
    idom[0] = 0;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while a > b {
                a = idom[a];
            }
            while b > a {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for i in 1..m {
            let b = rpo_list[i];
            let mut new = UNSEEN;
            for &p in &preds[b] {
                let pi = rpo[p];
                if idom[pi] == UNSEEN {
                    continue;
                }
                new = if new == UNSEEN { pi } else { intersect(&idom, pi, new) };
            }
            if new != idom[i] {
                idom[i] = new;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, b: usize| {
        // RPO positions: does `a` dominate `b`?
        let mut x = b;
        loop {
            if x == a {
                return true;
            }
            if x == 0 {
                return false;
            }
            x = idom[x];
        }
    };

    // Back edges; any other retreating edge makes the graph irreducible.
    let mut tails: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut headers = Vec::new();
    for &u in &rpo_list {
        for &v in &succ[u] {
            if rpo[v] <= rpo[u] {
                if !dominates(rpo[v], rpo[u]) {
                    return irreducible;
                }
                if tails[v].is_empty() {
                    headers.push(v);
                }
                tails[v].push(u);
            }
        }
    }
    if headers.is_empty() {
        let root = rpo_list.iter().map(|&b| Node::Block(b as u32)).collect();
        return Structure { class: CfgClass::Acyclic, root, loops: 0, max_depth: 0 };
    }

    // Natural loop bodies (one per header).
    let mut members: Vec<Vec<bool>> = Vec::with_capacity(headers.len());
    let mut sizes = Vec::with_capacity(headers.len());
    for &h in &headers {
        let mut inl = vec![false; n];
        inl[h] = true;
        let mut work: Vec<usize> = tails[h].clone();
        while let Some(x) = work.pop() {
            if inl[x] {
                continue;
            }
            inl[x] = true;
            work.extend(preds[x].iter().copied().filter(|&p| !inl[p]));
        }
        sizes.push(inl.iter().filter(|&&x| x).count());
        members.push(inl);
    }
    // Parent loop: the smallest other loop containing this loop's header. In a reducible
    // graph loops with different headers are nested or disjoint.
    let nl = headers.len();
    let mut parent = vec![usize::MAX; nl];
    for i in 0..nl {
        let mut best = usize::MAX;
        for j in 0..nl {
            if i != j && members[j][headers[i]] && sizes[j] > sizes[i] && (best == usize::MAX || sizes[j] < sizes[best]) {
                best = j;
            }
        }
        parent[i] = best;
    }
    // Innermost loop of each block.
    let mut inner = vec![usize::MAX; n];
    for b in 0..n {
        for l in 0..nl {
            if members[l][b] && (inner[b] == usize::MAX || sizes[l] < sizes[inner[b]]) {
                inner[b] = l;
            }
        }
    }
    let mut depth = vec![0usize; nl];
    for l in 0..nl {
        let mut p = parent[l];
        let mut d = 1;
        while p != usize::MAX {
            d += 1;
            p = parent[p];
        }
        depth[l] = d;
    }
    let max_depth = depth.iter().copied().max().unwrap_or(0);

    // Node of block `b` inside region `r` (`usize::MAX` = function): the child loop of `r`
    // that contains `b`, or the block itself.
    let node_in = |b: usize, r: usize| -> Option<(bool, usize)> {
        if r != usize::MAX && !members[r][b] {
            return None;
        }
        let mut l = inner[b];
        if l == r {
            return Some((false, b));
        }
        while l != usize::MAX && parent[l] != r {
            l = parent[l];
        }
        if l == usize::MAX {
            // `b` is not inside `r` at all (cannot happen for members).
            return None;
        }
        Some((true, l))
    };

    fn build(
        r: usize,
        n: usize,
        rpo_list: &[usize],
        rpo: &[usize],
        succ: &[Vec<usize>],
        headers: &[usize],
        node_in: &dyn Fn(usize, usize) -> Option<(bool, usize)>,
    ) -> Option<Vec<Node>> {
        // Region nodes: (is_loop, id), keyed for the in-degree table by `(is_loop, id)`.
        let key = |(is_loop, id): (bool, usize)| if is_loop { n + id } else { id };
        let rep = |(is_loop, id): (bool, usize)| if is_loop { rpo[headers[id]] } else { rpo[id] };
        let mut nodes: Vec<(bool, usize)> = Vec::new();
        let mut present = vec![false; n + headers.len()];
        for &b in rpo_list {
            if let Some(nd) = node_in(b, r) {
                if !present[key(nd)] {
                    present[key(nd)] = true;
                    nodes.push(nd);
                }
            }
        }
        let header = (r != usize::MAX).then(|| headers[r]);
        let mut indeg = vec![0usize; n + headers.len()];
        let mut out: Vec<Vec<(bool, usize)>> = vec![Vec::new(); n + headers.len()];
        for &b in rpo_list {
            let Some(nb) = node_in(b, r) else { continue };
            for &s in &succ[b] {
                if Some(s) == header {
                    continue; // back edge of this region
                }
                let Some(ns) = node_in(s, r) else { continue }; // exit of this region
                if ns == nb || out[key(nb)].contains(&ns) {
                    continue;
                }
                out[key(nb)].push(ns);
                indeg[key(ns)] += 1;
            }
        }
        let mut heap: BinaryHeap<Reverse<(usize, bool, usize)>> = BinaryHeap::new();
        for &nd in &nodes {
            if indeg[key(nd)] == 0 {
                heap.push(Reverse((rep(nd), nd.0, nd.1)));
            }
        }
        let mut order = Vec::with_capacity(nodes.len());
        while let Some(Reverse((_, is_loop, id))) = heap.pop() {
            let nd = (is_loop, id);
            order.push(nd);
            for &t in &out[key(nd)] {
                indeg[key(t)] -= 1;
                if indeg[key(t)] == 0 {
                    heap.push(Reverse((rep(t), t.0, t.1)));
                }
            }
        }
        if order.len() != nodes.len() {
            return None; // a cycle survived the collapse: not structurable
        }
        let mut res = Vec::with_capacity(order.len());
        for (is_loop, id) in order {
            if is_loop {
                let body = build(id, n, rpo_list, rpo, succ, headers, node_in)?;
                res.push(Node::Loop { header: headers[id] as u32, body });
            } else {
                res.push(Node::Block(id as u32));
            }
        }
        Some(res)
    }

    match build(usize::MAX, n, &rpo_list, &rpo, &succ, &headers, &node_in) {
        Some(root) => Structure { class: CfgClass::Loops, root, loops: nl, max_depth },
        None => irreducible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(edges: &[(Option<u32>, Option<u32>)]) -> Vec<BasicBlock> {
        edges
            .iter()
            .enumerate()
            .map(|(i, &(t, f))| BasicBlock { id: i as u32, start_pc: 4 * i as u32, insts: Vec::new(), fallthrough: f, branch_target: t })
            .collect()
    }

    fn flat(nodes: &[Node], out: &mut Vec<u32>) {
        for nd in nodes {
            match nd {
                Node::Block(b) => out.push(*b),
                Node::Loop { body, .. } => flat(body, out),
            }
        }
    }

    #[test]
    fn classes() {
        assert_eq!(analyze(&g(&[(None, None)])).class, CfgClass::Single);
        // Diamond 0 -> {1, 2} -> 3.
        let s = analyze(&g(&[(Some(2), Some(1)), (Some(3), None), (None, Some(3)), (None, None)]));
        assert_eq!(s.class, CfgClass::Acyclic);
        assert_eq!(s.root.first(), Some(&Node::Block(0)));
        assert_eq!(s.root.last(), Some(&Node::Block(3)));
        // Loop 0 -> 1 -> {1, 2}.
        let s = analyze(&g(&[(None, Some(1)), (Some(1), Some(2)), (None, None)]));
        assert_eq!(s.class, CfgClass::Loops);
        assert_eq!(s.root, vec![Node::Block(0), Node::Loop { header: 1, body: vec![Node::Block(1)] }, Node::Block(2)]);
        // Irreducible: 0 -> {1, 2}, 1 <-> 2.
        let s = analyze(&g(&[(Some(2), Some(1)), (Some(2), None), (Some(1), Some(3)), (None, None)]));
        assert_eq!(s.class, CfgClass::Irreducible);
    }

    #[test]
    fn loop_exit_block_ordered_after_loop() {
        // 0 -> 1 (header); 1 -> {3 (exit), 2}; 2 -> 1 (back edge); 3 end. DFS may put 3
        // between 1 and 2 in RPO; the region order must not.
        let s = analyze(&g(&[(None, Some(1)), (Some(3), Some(2)), (Some(1), None), (None, None)]));
        assert_eq!(s.class, CfgClass::Loops);
        assert_eq!(
            s.root,
            vec![Node::Block(0), Node::Loop { header: 1, body: vec![Node::Block(1), Node::Block(2)] }, Node::Block(3)]
        );
    }

    #[test]
    fn nested_loops_and_multi_level_exit() {
        // 0 -> 1 (outer header) -> 2 (inner header) -> {2 back, 3}; 3 -> {1 back, 4};
        // 2 also exits straight to 5 (two levels); 4 -> 5.
        let blocks = g(&[
            (None, Some(1)),
            (None, Some(2)),
            (Some(5), Some(6)),
            (Some(1), Some(4)),
            (None, Some(5)),
            (None, None),
            (Some(2), Some(3)),
        ]);
        let s = analyze(&blocks);
        assert_eq!(s.class, CfgClass::Loops);
        assert_eq!(s.loops, 2);
        assert_eq!(s.max_depth, 2);
        let mut order = Vec::new();
        flat(&s.root, &mut order);
        assert_eq!(order.len(), 7);
        let pos = |b: u32| order.iter().position(|&x| x == b).unwrap();
        assert!(pos(0) < pos(1) && pos(1) < pos(2) && pos(2) < pos(6) && pos(6) < pos(3));
        assert!(pos(3) < pos(4) && pos(4) < pos(5));
    }

    #[test]
    fn unreachable_blocks_are_dropped() {
        let s = analyze(&g(&[(None, None), (None, Some(2)), (None, None)]));
        assert_eq!(s.class, CfgClass::Acyclic);
        assert_eq!(s.root, vec![Node::Block(0)]);
    }
}
