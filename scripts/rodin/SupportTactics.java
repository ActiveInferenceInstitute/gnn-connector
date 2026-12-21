// SPDX-FileCopyrightText: 2026 Active Inference Institute
// SPDX-License-Identifier: Apache-2.0

package connector;

import java.util.Arrays;
import java.util.Set;
import org.eventb.core.ast.*;
import org.eventb.core.seqprover.*;
import org.eventb.core.seqprover.eventbExtensions.Tactics;

/** Native Rodin tactics for feasibility of the exported finite support relations. */
final class SupportTactics {
    private final IProofTree tree;
    private final IProofMonitor monitor;
    private final ITactic simplify;

    SupportTactics(IProofTree tree, IProofMonitor monitor, ITactic simplify) {
        this.tree = tree;
        this.monitor = monitor;
        this.simplify = simplify;
    }

    private IProofTreeNode[] pending() {
        return tree.getRoot().getOpenDescendants();
    }

    private void simplifyGoals() {
        for (var node : pending()) simplify.apply(node, monitor);
    }

    void apply() {
        // Substitute the enumerated relation in the goal using its defining axiom.
        for (var node : pending()) {
            var seq = node.getSequent();
            var used = Arrays.asList(seq.goal().getFreeIdentifiers());
            for (var hyp : seq.visibleHypIterable()) {
                if (hyp instanceof RelationalPredicate eq && eq.getTag() == Formula.EQUAL
                        && used.contains(eq.getLeft()) && eq.getRight() instanceof SetExtension) {
                    Tactics.eqE(eq).apply(node, monitor);
                    break;
                }
            }
        }
        // A child region follows its relation when active and resets otherwise.
        for (var node : pending()) {
            if (node.getSequent().goal() instanceof QuantifiedPredicate q
                    && q.getTag() == Formula.EXISTS
                    && q.getPredicate() instanceof AssociativePredicate both
                    && both.getTag() == Formula.LAND
                    && both.getChildren()[0] instanceof BinaryPredicate branch
                    && branch.getTag() == Formula.LIMP) {
                Tactics.doCase(branch.getLeft().toString()).apply(node, monitor);
            }
        }
        simplifyGoals();
        for (var node : pending()) {
            String witness = witness(node.getSequent().goal());
            if (witness != null) Tactics.exI(witness).apply(node, monitor);
        }
        // Rodin hides typing hypotheses such as s ∈ S. Make the carrier
        // partition available so the prover can derive s ∈ {idle, busy}.
        for (var node : pending()) {
            var hidden = ProverLib.collectPreds(node.getSequent().hiddenHypIterable());
            if (!hidden.isEmpty()) {
                Tactics.mngHyp(ProverFactory.makeShowHypAction(hidden)).apply(node, monitor);
            }
        }
        for (var node : pending()) {
            var visible = ProverLib.collectPreds(node.getSequent().visibleHypIterable());
            Tactics.mngHyp(ProverFactory.makeSelectHypAction(visible)).apply(node, monitor);
        }
        for (var node : pending()) {
            var used = Set.of(node.getSequent().goal().getFreeIdentifiers());
            for (var hyp : node.getSequent().visibleHypIterable()) {
                if (hyp instanceof RelationalPredicate eq && eq.getTag() == Formula.EQUAL
                        && eq.getRight() instanceof SetExtension set
                        && Arrays.stream(set.getMembers()).anyMatch(used::contains)) {
                    Tactics.eqE(eq).apply(node, monitor);
                    break;
                }
            }
        }
        // Expand the relational image, then membership of the resulting pair.
        for (int i = 0; i < 2; ++i) {
            for (var node : pending()) {
                var goal = node.getSequent().goal();
                if (goal instanceof RelationalPredicate rel && rel.getTag() == Formula.IN
                        && (rel.getRight().getTag() == Formula.RELIMAGE
                        || rel.getLeft().getTag() == Formula.MAPSTO)) {
                    var positions = Tactics.rmGetPositions(goal);
                    if (!positions.isEmpty()) {
                        Tactics.removeMembership(null, positions.get(0)).apply(node, monitor);
                    }
                }
            }
            simplifyGoals();
        }
        for (var node : pending()) {
            for (var hyp : node.getSequent().selectedHypIterable()) {
                if (hyp instanceof RelationalPredicate rel && rel.getTag() == Formula.IN
                        && rel.getRight() instanceof SetExtension) {
                    var positions = Tactics.rmGetPositions(hyp);
                    if (!positions.isEmpty()) {
                        Tactics.removeMembership(hyp, positions.get(0)).apply(node, monitor);
                        break;
                    }
                }
            }
        }
        simplifyGoals();
    }

    /** For identity and constant maps, try the current state or the common target.
     *  Rodin must still prove the instantiated predicate and well-definedness.
     */
    private static String witness(Predicate goal) {
        if (!(goal instanceof QuantifiedPredicate q) || q.getTag() != Formula.EXISTS
                || !(q.getPredicate() instanceof RelationalPredicate rel)
                || rel.getTag() != Formula.IN
                || !(rel.getRight() instanceof BinaryExpression image)
                || image.getTag() != Formula.RELIMAGE
                || !(image.getLeft() instanceof SetExtension relation)
                || !(image.getRight() instanceof SetExtension arg)
                || arg.getMembers().length != 1) return null;
        boolean identity = true, constant = true;
        Expression target = null;
        for (var entry : relation.getMembers()) {
            if (!(entry instanceof BinaryExpression pair) || pair.getTag() != Formula.MAPSTO) {
                return null;
            }
            identity &= pair.getLeft().equals(pair.getRight());
            constant &= target == null || target.equals(pair.getRight());
            target = pair.getRight();
        }
        if (target == null) return null;
        if (identity) return arg.getMembers()[0].toString();
        return constant ? target.toString() : null;
    }
}
