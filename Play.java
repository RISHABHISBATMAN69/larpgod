import client.Action;
import client.AgentClient;
import client.BoardState;
import client.EndInfo;
import client.StartInfo;
import client.TurnState;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Agent "larp god" for AgentWars (Isolation Arena) -- final build.
 *
 * Strategy: survival-first territory control, containment, and endgame space packing.
 * - Contested & visible: iterative-deepening 1-to-2-ply simultaneous search
 *   (exact collision rules, worst-case + observed-tendency blend at ply 1,
 *   maximin at ply 2) with usable-space Voronoi evaluation.
 * - Contested & hidden: legal fog-of-war opponent belief propagation + safe
 *   multi-source Voronoi partitioning.
 * - Separated endgame: Warnsdorff-ordered longest-simple-path DFS to pack the
 *   remaining chamber without splitting it.
 * - Bombs: proof-safe cd=2 kills (100% visible escape free of opponent collision),
 *   safe trail-clearing breakouts, and accurate earliest-blast evasion for unknown fuses.
 *
 * Final-build fixes vs. previous revision:
 *  1. Collision branches no longer mark the contested target tile as a trail,
 *     and no longer consume the pickup (both players bounced back).
 *  2. escapeDfs now models the moving player's own trail, so multi-step
 *     evasion from an unknown fuse is no longer over-estimated.
 *  3. hasCollisionFreeTwoStepEscape checks the step-2 tile against the
 *     opponent's position, restoring the "proof-safe" guarantee.
 *  4. countNewlyRevealedCells uses isSeen() (ever-explored) instead of
 *     isVisible() (currently-visible) to stop steering back into known tiles.
 *  5. Hot-path scratch buffers (dist/bfs/dfs/expand) are hoisted onto
 *     MatchMemory and reused across turns; per-turn allocation is now O(1).
 */
public final class Play {

    private static final double WORST_CASE_WEIGHT = 0.78;
    private static final double EXPECTED_REPLY_WEIGHT = 0.22;
    private static final double TIE_EPSILON = 1.5;

    private static final double WIN_SCORE = 100_000.0;
    private static final double LOSS_SCORE = -100_000.0;
    private static final double BOMB_DEATH_PENALTY = -80_000.0;
    private static final double BOMB_KILL_BONUS = 40_000.0;

    private Play() {}

    public static void main(String[] args) {
        AgentClient.run(
            env("SERVER_URL", "ws://localhost:8080/ws/agent"),
            env("MODE", "practice"),
            "larp god",
            env("TEAM_TOKEN", ""),
            envInt("VIEWER_PORT", 3000),
            new AgentClient.AgentHandler() {
                @Override
                public Object setupMatch(StartInfo start, Map<String, Object> tournamentState) {
                    return new MatchMemory(start);
                }

                @Override
                public Action onTurn(
                    TurnState state,
                    Object matchState,
                    Map<String, Object> tournamentState
                ) {
                    return chooseAction(state, (MatchMemory) matchState);
                }

                @Override
                public void onMatchEnd(
                    EndInfo end,
                    Object matchState,
                    Map<String, Object> tournamentState
                ) {
                    MatchMemory memory = (MatchMemory) matchState;
                    boolean won = end.didWin(memory.you);
                    boolean draw = end.isDraw();

                    int played = (int) tournamentState.getOrDefault("played", 0) + 1;
                    int wins = (int) tournamentState.getOrDefault("wins", 0) + (won ? 1 : 0);
                    int draws = (int) tournamentState.getOrDefault("draws", 0) + (draw ? 1 : 0);
                    int losses = (int) tournamentState.getOrDefault("losses", 0)
                        + (!draw && !won ? 1 : 0);

                    tournamentState.put("played", played);
                    tournamentState.put("wins", wins);
                    tournamentState.put("draws", draws);
                    tournamentState.put("losses", losses);

                    String outcome = draw ? "DRAW" : (won ? "WIN" : "LOSS");
                    System.out.println(
                        "[larp god] result=" + outcome
                            + " reason=" + end.reason
                            + " t=" + end.t
                            + " | played=" + played
                            + " W=" + wins
                            + " D=" + draws
                            + " L=" + losses
                    );
                }
            }
        );
    }

    private static Action chooseAction(TurnState state, MatchMemory memory) {
        long startNanos = System.nanoTime();
        long budgetMs = Math.min(220L, Math.max(40L, memory.turnTimeoutMs / 5L));
        long deadlineNanos = startNanos + budgetMs * 1_000_000L;

        memory.updateObservation(state);

        List<String> legalMoves = state.board.legalMoves(state.pos, state.opp);
        if (legalMoves.isEmpty()) {
            return Action.move("N");
        }

        GridSnapshot snap = new GridSnapshot(state, memory);

        // NOTE: if the rules ever allow placing your own bomb while the opponent's
        // bomb is already on the board, relax this guard to just `state.hasBomb`.
        if (state.hasBomb && state.placed == null) {
            int bombCd = chooseBombCountdown(state, snap, memory);
            if (bombCd >= 2) {
                return Action.placeBomb(bombCd);
            }
        }

        boolean oppReachable = isOpponentReachable(snap, memory);

        // Regime 1: Truly separated with no active bomb that can reopen walls -> pure space packing.
        if (!oppReachable && state.placed == null) {
            return chooseSeparatedMove(snap, memory, deadlineNanos);
        }

        // Regime 2A: Opponent visible -> 1-to-2-ply simultaneous search.
        if (snap.oppIdx >= 0 && snap.oppLegalCount > 0) {
            return chooseContestedVisibleMove(state, snap, memory, deadlineNanos);
        }

        // Regime 2B: Opponent hidden (or 0 moves) -> safe fog-of-war Voronoi + continuation.
        return chooseHiddenOpponentMove(state, snap, memory, deadlineNanos);
    }

    // -------------------------------------------------------------------------
    // Regime 1: Separated Endgame Space Packing (Warnsdorff Longest-Path DFS)
    // -------------------------------------------------------------------------

    private static Action chooseSeparatedMove(
        GridSnapshot snap,
        MatchMemory memory,
        long deadlineNanos
    ) {
        int[] moves = snap.myLegalMoves;
        int moveCount = snap.myLegalCount;
        double[] scores = new double[moveCount];
        double bestScore = Double.NEGATIVE_INFINITY;

        boolean prevMyBlocked = snap.blocked[snap.myIdx];
        snap.blocked[snap.myIdx] = true;

        try {
            long perMoveSlice = Math.max(10_000_000L, (deadlineNanos - System.nanoTime()) / Math.max(1, moveCount));
            for (int i = 0; i < moveCount; i++) {
                int next = moves[i];
                long moveDeadline = Math.min(deadlineNanos, System.nanoTime() + perMoveSlice);

                ComponentStats comp = analyzeComponent(snap, next, -1);
                int deg = countOpenNeighbors(snap, next, -1);

                double score;
                if (deg == 0) {
                    score = LOSS_SCORE;
                } else {
                    int longestPath = findLongestSimplePath(
                        snap,
                        next,
                        comp.cellCount,
                        18_000,
                        moveDeadline
                    );
                    double usable = comp.weightedArea - Math.max(0, comp.deadEnds - 1) * 0.90;
                    // Maximize true survival turns, then usable chamber size, then hug walls (lower degree).
                    score = longestPath * 1000.0
                        + usable * 110.0
                        - deg * 4.5
                        - comp.deadEnds * 8.0;
                    if (snap.pickupActive && next == snap.centerIdx) {
                        score += 25.0;
                    }
                }
                scores[i] = score;
                if (score > bestScore) {
                    bestScore = score;
                }
            }
        } finally {
            snap.blocked[snap.myIdx] = prevMyBlocked;
        }

        return pickBestAction(snap, moves, moveCount, scores, bestScore, memory);
    }

    private static int findLongestSimplePath(
        GridSnapshot snap,
        int start,
        int componentSize,
        int nodeBudget,
        long deadlineNanos
    ) {
        if (componentSize <= 1) {
            return 0;
        }
        int target = componentSize - 1;
        boolean[] visited = snap.dfsVisited;
        Arrays.fill(visited, false);
        visited[start] = true;

        int[] state = new int[] { 0, nodeBudget }; // [0] = bestDepth, [1] = remainingNodes
        dfsLongest(snap, start, 0, target, visited, state, deadlineNanos);
        visited[start] = false;
        return state[0];
    }

    private static void dfsLongest(
        GridSnapshot snap,
        int current,
        int depth,
        int target,
        boolean[] visited,
        int[] state,
        long deadlineNanos
    ) {
        if (depth > state[0]) {
            state[0] = depth;
            if (depth >= target) {
                return;
            }
        }
        if (--state[1] <= 0) {
            return;
        }
        if ((state[1] & 511) == 0 && System.nanoTime() >= deadlineNanos) {
            state[1] = 0;
            return;
        }

        int[] nbrs = snap.neighbors[current];
        int count = 0;
        int base = depth * 8; // per-depth scratch slice: children of `current` sit at depth `depth`.
        int[] cand = snap.dfsCand;
        int[] degs = snap.dfsDegs;

        for (int n : nbrs) {
            if (!snap.blocked[n] && !visited[n]) {
                int d = 0;
                for (int nn : snap.neighbors[n]) {
                    if (!snap.blocked[nn] && !visited[nn]) {
                        d++;
                    }
                }
                cand[base + count] = n;
                degs[base + count] = d;
                count++;
            }
        }

        // Insertion sort by ascending degree (Warnsdorff's heuristic): hugs edges and finds Hamiltonian paths fast.
        for (int i = 1; i < count; i++) {
            int c = cand[base + i];
            int d = degs[base + i];
            int j = i - 1;
            while (j >= 0 && degs[base + j] > d) {
                cand[base + j + 1] = cand[base + j];
                degs[base + j + 1] = degs[base + j];
                j--;
            }
            cand[base + j + 1] = c;
            degs[base + j + 1] = d;
        }

        for (int i = 0; i < count; i++) {
            int next = cand[base + i];
            visited[next] = true;
            dfsLongest(snap, next, depth + 1, target, visited, state, deadlineNanos);
            visited[next] = false;
            if (state[0] >= target || state[1] <= 0) {
                return;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Regime 2A: Contested & Visible Opponent (1-to-2-Ply Simultaneous Search)
    // -------------------------------------------------------------------------

    private static Action chooseContestedVisibleMove(
        TurnState state,
        GridSnapshot snap,
        MatchMemory memory,
        long deadlineNanos
    ) {
        int myCount = snap.myLegalCount;
        int oppCount = snap.oppLegalCount;
        int[] myMoves = snap.myLegalMoves;
        int[] oppMoves = snap.oppLegalMoves;

        double[] oppWeights = new double[oppCount];
        double totalOppWeight = 0.0;
        for (int j = 0; j < oppCount; j++) {
            String dir = snap.dirBetween(snap.oppIdx, oppMoves[j]);
            double w = 1.0 + memory.opponentDirectionCounts.getOrDefault(dir, 0);
            oppWeights[j] = w;
            totalOppWeight += w;
        }

        // Depth 1: guaranteed fast baseline (< 2 ms).
        double[][] ply1Matrix = new double[myCount][oppCount];
        double[] depth1Scores = new double[myCount];
        double bestDepth1 = Double.NEGATIVE_INFINITY;

        for (int i = 0; i < myCount; i++) {
            double worst = Double.POSITIVE_INFINITY;
            double weightedSum = 0.0;
            for (int j = 0; j < oppCount; j++) {
                double val = evaluateSimultaneousMove(
                    state,
                    snap,
                    snap.myIdx,
                    snap.oppIdx,
                    myMoves[i],
                    oppMoves[j],
                    snap.pickupActive,
                    1,
                    false,
                    deadlineNanos
                );
                ply1Matrix[i][j] = val;
                if (val < worst) {
                    worst = val;
                }
                weightedSum += val * oppWeights[j];
            }
            double expected = totalOppWeight > 0.0 ? weightedSum / totalOppWeight : worst;
            double combined = combineReplyScores(worst, expected);
            depth1Scores[i] = combined;
            if (combined > bestDepth1) {
                bestDepth1 = combined;
            }
        }

        // Depth 2: refine every move with 1 extra simultaneous maximin ply if time permits.
        double[] depth2Scores = new double[myCount];
        double bestDepth2 = Double.NEGATIVE_INFINITY;
        boolean completedDepth2 = true;

        for (int i = 0; i < myCount; i++) {
            if (System.nanoTime() >= deadlineNanos) {
                completedDepth2 = false;
                break;
            }
            // Order opponent replies worst-first using depth-1 scores.
            int[] oppOrder = sortedIndicesAscending(ply1Matrix[i]);
            double worst = Double.POSITIVE_INFINITY;
            double weightedSum = 0.0;

            for (int idx = 0; idx < oppCount; idx++) {
                if (System.nanoTime() >= deadlineNanos) {
                    completedDepth2 = false;
                    break;
                }
                int j = oppOrder[idx];
                double val = evaluateSimultaneousMove(
                    state,
                    snap,
                    snap.myIdx,
                    snap.oppIdx,
                    myMoves[i],
                    oppMoves[j],
                    snap.pickupActive,
                    1,
                    true,
                    deadlineNanos
                );
                if (val < worst) {
                    worst = val;
                }
                weightedSum += val * oppWeights[j];
            }
            if (!completedDepth2) {
                break;
            }
            double expected = totalOppWeight > 0.0 ? weightedSum / totalOppWeight : worst;
            double combined = combineReplyScores(worst, expected);
            depth2Scores[i] = combined;
            if (combined > bestDepth2) {
                bestDepth2 = combined;
            }
        }

        if (completedDepth2) {
            return pickBestAction(snap, myMoves, myCount, depth2Scores, bestDepth2, memory);
        }
        return pickBestAction(snap, myMoves, myCount, depth1Scores, bestDepth1, memory);
    }

    private static double combineReplyScores(double worst, double expected) {
        // Never allow expected-reply optimism to override a forced loss or bomb suicide.
        if (worst <= -50_000.0) {
            return worst;
        }
        return WORST_CASE_WEIGHT * worst + EXPECTED_REPLY_WEIGHT * expected;
    }

    private static double evaluateSimultaneousMove(
        TurnState state,
        GridSnapshot snap,
        int myBefore,
        int oppBefore,
        int myTarget,
        int oppTarget,
        boolean pickupBefore,
        int ply,
        boolean expandNextPly,
        long deadlineNanos
    ) {
        boolean collision = (myTarget == oppTarget);
        int myAfter = collision ? myBefore : myTarget;
        int oppAfter = collision ? oppBefore : oppTarget;

        // FIX 1: on collision both players bounce back, so neither the contested
        // tile nor the pickup are consumed.
        boolean gotPickup = !collision && pickupBefore && myTarget == snap.centerIdx;
        boolean oppGotPickup = !collision && pickupBefore && oppTarget == snap.centerIdx;
        boolean pickupAfter = pickupBefore && !gotPickup && !oppGotPickup;

        // FIX 1: collision produces no trail (nobody left their tile); non-collision
        // makes each player's old tile a trail, exactly as before.
        int trailA = collision ? -1 : myBefore;
        int trailB = collision ? -1 : oppBefore;

        boolean prevA = false;
        boolean prevB = false;
        if (trailA >= 0) {
            prevA = snap.blocked[trailA];
            snap.blocked[trailA] = true;
        }
        if (trailB >= 0) {
            prevB = snap.blocked[trailB];
            snap.blocked[trailB] = true;
        }

        try {
            // Check exact blast detonation if this ply reaches a known bomb's detonation turn.
            if (snap.bombIdx >= 0 && snap.bombKnownCd) {
                int remAfterThisPly = snap.bombBlastTurn - (state.t + ply - 1);
                if (remAfterThisPly == 0) {
                    boolean iDie = snap.chebyshev(myAfter, snap.bombIdx) <= 1;
                    boolean oppDies = snap.chebyshev(oppAfter, snap.bombIdx) <= 1;
                    if (iDie && oppDies) {
                        return 0.0;
                    }
                    if (iDie) {
                        return LOSS_SCORE;
                    }
                    if (oppDies) {
                        return WIN_SCORE;
                    }
                }
            }

            // Check immediate NO_MOVES on the turn following this ply.
            int myMovesAfter = countOpenNeighbors(snap, myAfter, oppAfter);
            int oppMovesAfter = countOpenNeighbors(snap, oppAfter, myAfter);
            boolean bombStillActive = snap.bombIdx >= 0
                && (!snap.bombKnownCd || snap.bombBlastTurn > (state.t + ply - 1));

            if (!bombStillActive) {
                if (myMovesAfter == 0 && oppMovesAfter == 0) {
                    return 0.0;
                }
                if (myMovesAfter == 0) {
                    return LOSS_SCORE + ply * 50.0;
                }
                if (oppMovesAfter == 0) {
                    return WIN_SCORE - ply * 50.0;
                }
            }

            // Static evaluation at leaf or when expanding ply 2 is unnecessary / out of time.
            double pickupDelta = (gotPickup ? 95.0 : 0.0) - (oppGotPickup ? 95.0 : 0.0);

            if (!expandNextPly || System.nanoTime() >= deadlineNanos) {
                return evaluateStaticContested(
                    state,
                    snap,
                    myAfter,
                    oppAfter,
                    pickupAfter,
                    ply,
                    myMovesAfter,
                    oppMovesAfter
                ) + pickupDelta;
            }

            // Expand ply 2 using pure maximin with alpha-beta style floor cutoffs.
            int[] myNextList = snap.expandMyNext;
            int myNextCount = fillOpenNeighbors(snap, myAfter, oppAfter, myNextList);
            int[] oppNextList = snap.expandOppNext;
            int oppNextCount = fillOpenNeighbors(snap, oppAfter, myAfter, oppNextList);

            if (myNextCount == 0 || oppNextCount == 0) {
                return evaluateStaticContested(
                    state,
                    snap,
                    myAfter,
                    oppAfter,
                    pickupAfter,
                    ply,
                    myMovesAfter,
                    oppMovesAfter
                ) + pickupDelta;
            }

            // Order opponent replies closer to us first to trigger faster maximin cutoffs.
            orderByProximity(snap, oppNextList, oppNextCount, myAfter);

            double bestGuaranteed = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < myNextCount; i++) {
                double worstReply = Double.POSITIVE_INFINITY;
                for (int j = 0; j < oppNextCount; j++) {
                    double leaf = evaluateSimultaneousMove(
                        state,
                        snap,
                        myAfter,
                        oppAfter,
                        myNextList[i],
                        oppNextList[j],
                        pickupAfter,
                        ply + 1,
                        false,
                        deadlineNanos
                    );
                    if (leaf < worstReply) {
                        worstReply = leaf;
                        if (worstReply <= bestGuaranteed) {
                            break; // This move cannot beat our already guaranteed floor.
                        }
                    }
                }
                if (worstReply > bestGuaranteed) {
                    bestGuaranteed = worstReply;
                }
            }

            return bestGuaranteed + pickupDelta;
        } finally {
            if (trailA >= 0) {
                snap.blocked[trailA] = prevA;
            }
            if (trailB >= 0) {
                snap.blocked[trailB] = prevB;
            }
        }
    }

    private static double evaluateStaticContested(
        TurnState state,
        GridSnapshot snap,
        int myPos,
        int oppPos,
        boolean pickupActive,
        int ply,
        int myMob,
        int oppMob
    ) {
        double score = 0.0;

        // Bomb survival takes priority over territory when an active bomb exists.
        if (snap.bombIdx >= 0) {
            int remMoves = remainingMovesAfterPly(state, snap, ply);
            if (remMoves >= 0) {
                boolean iCanEscape = canEscapeBlast(snap, myPos, snap.bombIdx, remMoves, false);
                if (!iCanEscape) {
                    return BOMB_DEATH_PENALTY + snap.chebyshev(myPos, snap.bombIdx) * 80.0;
                }
                if (snap.bombKnownCd) {
                    boolean oppCanEscape = canEscapeBlast(snap, oppPos, snap.bombIdx, remMoves, false);
                    if (!oppCanEscape) {
                        score += BOMB_KILL_BONUS;
                    }
                } else {
                    // Unknown opponent fuse: also avoid lingering inside the 3x3 blast zone unnecessarily.
                    if (snap.chebyshev(myPos, snap.bombIdx) <= 1) {
                        score -= 400.0;
                    }
                }
            }
        }

        int[] myDist = snap.distMy;
        int[] oppDist = snap.distOpp;
        bfsDistances(snap, myPos, oppPos, myDist);
        bfsDistances(snap, oppPos, myPos, oppDist);

        boolean connected = false;
        double myArea = 0.0;
        double oppArea = 0.0;
        double myExclusive = 0.0;
        double oppExclusive = 0.0;
        double voronoiDiff = 0.0;
        int myDeadEnds = 0;
        int oppDeadEnds = 0;

        for (int c = 0; c < snap.cellCount; c++) {
            int md = myDist[c];
            int od = oppDist[c];
            if (md < 0 && od < 0) {
                continue;
            }
            double w = snap.cellWeight[c];
            if (md >= 0 && od >= 0) {
                connected = true;
            }
            if (md >= 0) {
                myArea += w;
                if (md > 1 && isDeadEndCell(snap, c, oppPos)) {
                    myDeadEnds++;
                }
            }
            if (od >= 0) {
                oppArea += w;
                if (od > 1 && isDeadEndCell(snap, c, myPos)) {
                    oppDeadEnds++;
                }
            }
            if (md >= 0 && od < 0) {
                myExclusive += w;
                voronoiDiff += w;
            } else if (od >= 0 && md < 0) {
                oppExclusive += w;
                voronoiDiff -= w;
            } else if (md < od) {
                voronoiDiff += w;
            } else if (od < md) {
                voronoiDiff -= w;
            }
        }

        double myUsable = Math.max(0.0, myArea - Math.max(0, myDeadEnds - 1) * 0.85);
        double oppUsable = Math.max(0.0, oppArea - Math.max(0, oppDeadEnds - 1) * 0.85);

        if (!connected) {
            // Separated inside search tree: pure survival margin decides the match.
            score += (myUsable - oppUsable) * 140.0 + myUsable * 20.0;
            if (myMob == 0) {
                score += LOSS_SCORE;
            } else if (myMob >= 2) {
                // Mild wall-hugging bias when separated so we don't carve through our own room.
                score -= myMob * 2.5;
            }
            return score;
        }

        score += voronoiDiff * 24.0
            + (myUsable - oppUsable) * 16.0
            + myUsable * 10.0
            + (myExclusive - oppExclusive) * 10.0
            + myMob * 8.0
            - oppMob * 4.5;

        if (myMob == 0) {
            score += LOSS_SCORE;
        } else if (myMob == 1) {
            score -= 65.0;
        }
        if (oppMob == 1) {
            score += 32.0;
        }

        // Mild center control while contested so we cut across the board rather than hugging outer walls.
        score += (4 - snap.chebyshev(myPos, snap.centerIdx)) * 1.5;

        if (pickupActive) {
            int mdc = myDist[snap.centerIdx];
            int odc = oppDist[snap.centerIdx];
            if (mdc > 0 && (odc < 0 || mdc < odc)) {
                score += Math.max(4.0, 26.0 - mdc * 4.0);
            }
        }

        return score;
    }

    // -------------------------------------------------------------------------
    // Regime 2B: Opponent Hidden (Fog-of-War Belief Voronoi + Continuation)
    // -------------------------------------------------------------------------

    private static Action chooseHiddenOpponentMove(
        TurnState state,
        GridSnapshot snap,
        MatchMemory memory,
        long deadlineNanos
    ) {
        int moveCount = snap.myLegalCount;
        int[] moves = snap.myLegalMoves;
        double[] scores = new double[moveCount];
        double bestScore = Double.NEGATIVE_INFINITY;

        boolean prevMyBlocked = snap.blocked[snap.myIdx];
        snap.blocked[snap.myIdx] = true;

        try {
            // Multi-source BFS from all legally possible hidden opponent tiles.
            int[] oppMinDist = snap.distOpp;
            bfsMultiSourceDistances(snap, memory.oppPossible, oppMinDist);

            for (int i = 0; i < moveCount; i++) {
                int next = moves[i];
                double score = 0.0;

                if (snap.bombIdx >= 0) {
                    int remMoves = remainingMovesAfterPly(state, snap, 1);
                    if (remMoves >= 0) {
                        boolean iCanEscape = canEscapeBlast(snap, next, snap.bombIdx, remMoves, false);
                        if (!iCanEscape) {
                            scores[i] = BOMB_DEATH_PENALTY + snap.chebyshev(next, snap.bombIdx) * 80.0;
                            bestScore = Math.max(bestScore, scores[i]);
                            continue;
                        }
                        if (!snap.bombKnownCd && snap.chebyshev(next, snap.bombIdx) <= 1) {
                            score -= 400.0;
                        }
                    }
                }

                int myMob = countOpenNeighbors(snap, next, -1);
                if (myMob == 0 && snap.bombIdx < 0) {
                    scores[i] = LOSS_SCORE;
                    bestScore = Math.max(bestScore, scores[i]);
                    continue;
                }

                int[] myDist = snap.distMy;
                bfsDistances(snap, next, -1, myDist);

                double myArea = 0.0;
                double safeVoronoi = 0.0;
                int deadEnds = 0;
                int compCells = 0;
                for (int c = 0; c < snap.cellCount; c++) {
                    int md = myDist[c];
                    if (md < 0) {
                        continue;
                    }
                    compCells++;
                    double w = snap.cellWeight[c];
                    myArea += w;
                    if (md > 1 && isDeadEndCell(snap, c, -1)) {
                        deadEnds++;
                    }
                    int od = oppMinDist[c];
                    if (od < 0 || md < od) {
                        safeVoronoi += w;
                    } else if (od < md) {
                        safeVoronoi -= w * 0.45;
                    }
                }

                double usable = Math.max(0.0, myArea - Math.max(0, deadEnds - 1) * 0.85);
                int shortPath = findLongestSimplePath(
                    snap,
                    next,
                    Math.min(compCells, 10),
                    2_500,
                    deadlineNanos
                );

                score += usable * 35.0
                    + safeVoronoi * 18.0
                    + shortPath * 22.0
                    + myMob * 9.0
                    + (4 - snap.chebyshev(next, snap.centerIdx)) * 2.0
                    + countNewlyRevealedCells(state.board, snap, next) * 2.5;

                if (myMob == 1) {
                    score -= 65.0;
                }
                if (snap.pickupActive) {
                    if (next == snap.centerIdx) {
                        score += 95.0;
                    } else {
                        int mdc = myDist[snap.centerIdx];
                        int odc = oppMinDist[snap.centerIdx];
                        if (mdc > 0 && (odc < 0 || mdc <= odc)) {
                            score += Math.max(4.0, 28.0 - mdc * 4.5);
                        }
                    }
                }

                scores[i] = score;
                if (score > bestScore) {
                    bestScore = score;
                }
            }
        } finally {
            snap.blocked[snap.myIdx] = prevMyBlocked;
        }

        return pickBestAction(snap, moves, moveCount, scores, bestScore, memory);
    }

    // -------------------------------------------------------------------------
    // Bomb Placement Logic (Proof-Safe Kill & Emergency Breakout)
    // -------------------------------------------------------------------------

    private static int chooseBombCountdown(
        TurnState state,
        GridSnapshot snap,
        MatchMemory memory
    ) {
        // Tactic 1: Guaranteed cd=2 elimination when opponent is visible nearby.
        // Because radius-2 around our tile is 100% inside our 5x5 vision window,
        // our own 2-step escape path has zero fog-of-war uncertainty.
        if (snap.oppIdx >= 0
            && snap.oppLegalCount > 0
            && snap.chebyshev(snap.myIdx, snap.oppIdx) <= 2) {
            boolean allRepliesWin = true;
            for (int j = 0; j < snap.oppLegalCount; j++) {
                int oppNext = snap.oppLegalMoves[j];
                // While we stay on myIdx placing the bomb, opp moves oppIdx -> oppNext (leaving trail at oppIdx).
                boolean prevOppTrail = snap.blocked[snap.oppIdx];
                boolean prevBomb = snap.blocked[snap.myIdx];
                snap.blocked[snap.oppIdx] = true;
                snap.blocked[snap.myIdx] = true;
                try {
                    boolean oppCanEscape = canEscapeBlast(snap, oppNext, snap.myIdx, 2, false);
                    boolean iHaveCollisionFreeEscape = hasCollisionFreeTwoStepEscape(
                        snap,
                        snap.myIdx,
                        oppNext
                    );
                    if (oppCanEscape || !iHaveCollisionFreeEscape) {
                        allRepliesWin = false;
                        break;
                    }
                } finally {
                    snap.blocked[snap.oppIdx] = prevOppTrail;
                    snap.blocked[snap.myIdx] = prevBomb;
                }
            }
            if (allRepliesWin) {
                return 2;
            }
        }

        // Tactic 2: Safe emergency trail-clearing breakout if trapped in a tiny chamber.
        ComponentStats currentComp = analyzeComponent(snap, snap.myIdx, snap.oppIdx);
        if (currentComp.cellCount <= 6 && hasCollisionFreeTwoStepEscape(snap, snap.myIdx, snap.oppIdx)) {
            boolean[] backup = snap.blocked.clone();
            int clearedTrails = 0;
            try {
                int br = snap.myIdx / snap.size;
                int bc = snap.myIdx % snap.size;
                for (int dr = -1; dr <= 1; dr++) {
                    for (int dc = -1; dc <= 1; dc++) {
                        int r = br + dr;
                        int c = bc + dc;
                        if (r >= 0 && r < snap.size && c >= 0 && c < snap.size) {
                            int idx = r * snap.size + c;
                            if (state.board.isTrail(r, c)) {
                                snap.blocked[idx] = false;
                                clearedTrails++;
                            }
                        }
                    }
                }
                if (clearedTrails > 0) {
                    ComponentStats afterBlast = analyzeComponent(snap, snap.myIdx, snap.oppIdx);
                    if (afterBlast.cellCount >= currentComp.cellCount + 6) {
                        return 2;
                    }
                }
            } finally {
                System.arraycopy(backup, 0, snap.blocked, 0, backup.length);
            }
        }

        return -1;
    }

    private static boolean hasCollisionFreeTwoStepEscape(
        GridSnapshot snap,
        int bombPos,
        int oppPos
    ) {
        for (int step1 : snap.neighbors[bombPos]) {
            if (snap.blocked[step1] || step1 == oppPos) {
                continue;
            }
            // If opponent is visible, ensure they cannot collide with our step1 on turn t+1.
            if (oppPos >= 0 && snap.chebyshev(step1, oppPos) <= 1) {
                continue;
            }
            for (int step2 : snap.neighbors[step1]) {
                if (step2 == bombPos || step2 == step1 || snap.blocked[step2] || step2 == oppPos) {
                    continue;
                }
                // FIX 3: step2 must also be collision-free at t+2, otherwise the
                // opponent can meet us on the second step and the "proof-safe"
                // guarantee breaks.
                if (snap.chebyshev(step2, bombPos) > 1
                    && (oppPos < 0 || snap.chebyshev(step2, oppPos) > 1)) {
                    return true;
                }
            }
        }
        return false;
    }

    private static int remainingMovesAfterPly(TurnState state, GridSnapshot snap, int ply) {
        if (snap.bombIdx < 0) {
            return -1;
        }
        int turnAtPly = state.t + ply - 1;
        if (snap.bombKnownCd) {
            return Math.max(0, snap.bombBlastTurn - turnAtPly);
        }
        // Opponent's bomb: earliest legal detonation is pt + 2.
        int earliestBlast = snap.bombPlacedTurn + 2;
        return Math.max(0, earliestBlast - turnAtPly);
    }

    private static boolean canEscapeBlast(
        GridSnapshot snap,
        int startPos,
        int bombPos,
        int movesRemaining,
        boolean requireVisible
    ) {
        if (movesRemaining == 0) {
            return snap.chebyshev(startPos, bombPos) > 1;
        }
        boolean[] visited = snap.dfsVisited;
        Arrays.fill(visited, false);
        visited[startPos] = true;
        return escapeDfs(snap, startPos, bombPos, movesRemaining, visited, requireVisible);
    }

    private static boolean escapeDfs(
        GridSnapshot snap,
        int current,
        int bombPos,
        int remaining,
        boolean[] visited,
        boolean requireVisible
    ) {
        if (remaining == 0) {
            return snap.chebyshev(current, bombPos) > 1;
        }
        for (int next : snap.neighbors[current]) {
            if (visited[next] || snap.blocked[next] || next == bombPos) {
                continue;
            }
            if (requireVisible && snap.cellWeight[next] < 0.99) {
                continue;
            }
            // FIX 2: leaving `current` turns it into a trail, which blocks any
            // other branch that would need to route back through it. Model that
            // so multi-step evasion from an unknown fuse is not over-estimated.
            boolean prevBlocked = snap.blocked[current];
            snap.blocked[current] = true;
            visited[next] = true;
            boolean ok = escapeDfs(snap, next, bombPos, remaining - 1, visited, requireVisible);
            visited[next] = false;
            snap.blocked[current] = prevBlocked;
            if (ok) {
                return true;
            }
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Graph & Geometry Utilities
    // -------------------------------------------------------------------------

    private static boolean isOpponentReachable(GridSnapshot snap, MatchMemory memory) {
        int[] dist = snap.distMy;
        bfsDistances(snap, snap.myIdx, -1, dist);
        if (snap.oppIdx >= 0) {
            if (dist[snap.oppIdx] >= 0) {
                return true;
            }
            for (int n : snap.neighbors[snap.oppIdx]) {
                if (dist[n] >= 0) {
                    return true;
                }
            }
            return false;
        }
        for (int c = 0; c < snap.cellCount; c++) {
            if (memory.oppPossible[c] && dist[c] >= 0) {
                return true;
            }
        }
        return false;
    }

    private static void bfsDistances(
        GridSnapshot snap,
        int start,
        int extraBlocked,
        int[] distOut
    ) {
        Arrays.fill(distOut, -1);
        int[] q = snap.bfsQueue;
        int head = 0;
        int tail = 0;
        distOut[start] = 0;
        q[tail++] = start;

        while (head < tail) {
            int cur = q[head++];
            int nextDist = distOut[cur] + 1;
            for (int n : snap.neighbors[cur]) {
                if (distOut[n] >= 0 || snap.blocked[n] || n == extraBlocked) {
                    continue;
                }
                distOut[n] = nextDist;
                q[tail++] = n;
            }
        }
    }

    private static void bfsMultiSourceDistances(
        GridSnapshot snap,
        boolean[] sources,
        int[] distOut
    ) {
        Arrays.fill(distOut, -1);
        int[] q = snap.bfsQueue;
        int head = 0;
        int tail = 0;
        for (int c = 0; c < snap.cellCount; c++) {
            if (sources[c] && !snap.blocked[c]) {
                distOut[c] = 0;
                q[tail++] = c;
            }
        }
        while (head < tail) {
            int cur = q[head++];
            int nextDist = distOut[cur] + 1;
            for (int n : snap.neighbors[cur]) {
                if (distOut[n] >= 0 || snap.blocked[n]) {
                    continue;
                }
                distOut[n] = nextDist;
                q[tail++] = n;
            }
        }
    }

    private static ComponentStats analyzeComponent(
        GridSnapshot snap,
        int start,
        int extraBlocked
    ) {
        int[] dist = snap.distMy;
        bfsDistances(snap, start, extraBlocked, dist);
        int cells = 0;
        int deadEnds = 0;
        double weighted = 0.0;
        for (int c = 0; c < snap.cellCount; c++) {
            if (dist[c] >= 0) {
                cells++;
                weighted += snap.cellWeight[c];
                if (dist[c] > 1 && isDeadEndCell(snap, c, extraBlocked)) {
                    deadEnds++;
                }
            }
        }
        return new ComponentStats(cells, deadEnds, weighted);
    }

    private static boolean isDeadEndCell(GridSnapshot snap, int cell, int extraBlocked) {
        int open = 0;
        for (int n : snap.neighbors[cell]) {
            if (!snap.blocked[n] && n != extraBlocked) {
                if (++open > 1) {
                    return false;
                }
            }
        }
        return open <= 1;
    }

    private static int countOpenNeighbors(GridSnapshot snap, int pos, int extraBlocked) {
        int count = 0;
        for (int n : snap.neighbors[pos]) {
            if (!snap.blocked[n] && n != extraBlocked) {
                count++;
            }
        }
        return count;
    }

    private static int fillOpenNeighbors(
        GridSnapshot snap,
        int pos,
        int extraBlocked,
        int[] out
    ) {
        int count = 0;
        for (int n : snap.neighbors[pos]) {
            if (!snap.blocked[n] && n != extraBlocked) {
                out[count++] = n;
            }
        }
        return count;
    }

    private static void orderByProximity(
        GridSnapshot snap,
        int[] cells,
        int count,
        int target
    ) {
        for (int i = 1; i < count; i++) {
            int c = cells[i];
            int d = snap.chebyshev(c, target);
            int j = i - 1;
            while (j >= 0 && snap.chebyshev(cells[j], target) > d) {
                cells[j + 1] = cells[j];
                j--;
            }
            cells[j + 1] = c;
        }
    }

    private static int[] sortedIndicesAscending(double[] values) {
        int n = values.length;
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) {
            idx[i] = i;
        }
        for (int i = 1; i < n; i++) {
            int key = idx[i];
            double v = values[key];
            int j = i - 1;
            while (j >= 0 && values[idx[j]] > v) {
                idx[j + 1] = idx[j];
                j--;
            }
            idx[j + 1] = key;
        }
        return idx;
    }

    private static int countNewlyRevealedCells(BoardState board, GridSnapshot snap, int nextIdx) {
        int nr = nextIdx / snap.size;
        int nc = nextIdx % snap.size;
        int rMin = Math.max(0, nr - 2);
        int rMax = Math.min(snap.size - 1, nr + 2);
        int cMin = Math.max(0, nc - 2);
        int cMax = Math.min(snap.size - 1, nc + 2);
        int newlyVisible = 0;
        for (int r = rMin; r <= rMax; r++) {
            for (int c = cMin; c <= cMax; c++) {
                // FIX 4: use isSeen() (ever explored) rather than isVisible()
                // (currently visible) so we don't keep rewarding known tiles.
                if (!board.isSeen(r, c) && !board.isObstacle(r, c)) {
                    newlyVisible++;
                }
            }
        }
        return newlyVisible;
    }

    private static Action pickBestAction(
        GridSnapshot snap,
        int[] moves,
        int moveCount,
        double[] scores,
        double bestScore,
        MatchMemory memory
    ) {
        List<String> nearBest = new ArrayList<>();
        for (int i = 0; i < moveCount; i++) {
            if (scores[i] >= bestScore - TIE_EPSILON) {
                nearBest.add(snap.dirBetween(snap.myIdx, moves[i]));
            }
        }
        if (nearBest.isEmpty()) {
            return Action.move(snap.dirBetween(snap.myIdx, moves[0]));
        }
        return Action.move(nearBest.get(memory.random.nextInt(nearBest.size())));
    }

    // -------------------------------------------------------------------------
    // Data Structures & Match Memory
    // -------------------------------------------------------------------------

    private static final class ComponentStats {
        private final int cellCount;
        private final int deadEnds;
        private final double weightedArea;

        private ComponentStats(int cellCount, int deadEnds, double weightedArea) {
            this.cellCount = cellCount;
            this.deadEnds = deadEnds;
            this.weightedArea = weightedArea;
        }
    }

    private static final class GridSnapshot {
        private final int size;
        private final int cellCount;
        private final int centerIdx;
        private final int myIdx;
        private final int oppIdx;
        private final boolean pickupActive;

        private final int bombIdx;
        private final int bombPlacedTurn;
        private final boolean bombKnownCd;
        private final int bombBlastTurn;

        private final int[][] neighbors;
        private final String[][] neighborDirs;
        private final boolean[] blocked;
        private final double[] cellWeight;

        private final int[] myLegalMoves = new int[8];
        private final int myLegalCount;
        private final int[] oppLegalMoves = new int[8];
        private final int oppLegalCount;

        // Scratch buffers shared across turns via MatchMemory (FIX 5).
        private final int[] distMy;
        private final int[] distOpp;
        private final int[] bfsQueue;
        private final boolean[] dfsVisited;
        private final int[] dfsCand;
        private final int[] dfsDegs;
        private final int[] expandMyNext;
        private final int[] expandOppNext;

        private GridSnapshot(TurnState state, MatchMemory memory) {
            BoardState board = state.board;
            this.size = board.size;
            this.cellCount = size * size;
            this.centerIdx = (size / 2) * size + (size / 2);
            this.neighbors = memory.neighbors;
            this.neighborDirs = memory.neighborDirs;

            this.myIdx = state.pos[0] * size + state.pos[1];
            this.oppIdx = state.opp == null ? -1 : state.opp[0] * size + state.opp[1];
            this.pickupActive = state.pickup;

            if (state.placed != null && state.placed.pos != null) {
                this.bombIdx = state.placed.pos[0] * size + state.placed.pos[1];
                this.bombPlacedTurn = state.placed.pt;
                this.bombKnownCd = state.placed.cd != null;
                this.bombBlastTurn = bombKnownCd ? (state.placed.pt + state.placed.cd) : -1;
            } else {
                this.bombIdx = -1;
                this.bombPlacedTurn = -1;
                this.bombKnownCd = false;
                this.bombBlastTurn = -1;
            }

            this.blocked = new boolean[cellCount];
            this.cellWeight = new double[cellCount];
            for (int r = 0; r < size; r++) {
                for (int c = 0; c < size; c++) {
                    int idx = r * size + c;
                    blocked[idx] = board.isBlocked(r, c);
                    if (board.isVisible(r, c)) {
                        cellWeight[idx] = 1.0;
                    } else if (board.isSeen(r, c)) {
                        cellWeight[idx] = 0.75;
                    } else {
                        cellWeight[idx] = 0.55;
                    }
                }
            }

            this.myLegalCount = fillOpenNeighbors(this, myIdx, oppIdx, myLegalMoves);
            this.oppLegalCount = oppIdx >= 0
                ? fillOpenNeighbors(this, oppIdx, myIdx, oppLegalMoves)
                : 0;

            this.distMy = memory.scratchDistMy;
            this.distOpp = memory.scratchDistOpp;
            this.bfsQueue = memory.scratchBfsQueue;
            this.dfsVisited = memory.scratchDfsVisited;
            this.dfsCand = memory.scratchDfsCand;
            this.dfsDegs = memory.scratchDfsDegs;
            this.expandMyNext = memory.scratchExpandMy;
            this.expandOppNext = memory.scratchExpandOpp;
        }

        private int chebyshev(int a, int b) {
            return Math.max(Math.abs((a / size) - (b / size)), Math.abs((a % size) - (b % size)));
        }

        private String dirBetween(int from, int to) {
            int[] nbrs = neighbors[from];
            String[] dirs = neighborDirs[from];
            for (int i = 0; i < nbrs.length; i++) {
                if (nbrs[i] == to) {
                    return dirs[i];
                }
            }
            return "N";
        }
    }

    private static final class MatchMemory {
        private final String you;
        private final int size;
        private final int cellCount;
        private final long turnTimeoutMs;
        private final Random random;

        private final int[][] neighbors;
        private final String[][] neighborDirs;
        private final Map<String, Integer> opponentDirectionCounts = new LinkedHashMap<>();
        private final boolean[] oppPossible;

        // Cross-turn scratch buffers (FIX 5). Pure scratch: every consumer resets
        // the relevant slice before reading it, so no per-turn clearing is needed.
        private final int[] scratchDistMy;
        private final int[] scratchDistOpp;
        private final int[] scratchBfsQueue;
        private final boolean[] scratchDfsVisited;
        private final int[] scratchDfsCand;
        private final int[] scratchDfsDegs;
        private final int[] scratchExpandMy = new int[8];
        private final int[] scratchExpandOpp = new int[8];

        private int lastExactOppIdx = -1;
        private int lastExactOppTurn = -1;
        private int lastProcessedTurn = -1;
        private int prevPlacedBombIdx = -1;

        private MatchMemory(StartInfo start) {
            this.you = start.you;
            this.size = start.size;
            this.cellCount = size * size;
            this.turnTimeoutMs = start.turnTimeoutMs > 0 ? start.turnTimeoutMs : 5000L;
            this.random = new Random(start.matchId == null ? 0 : start.matchId.hashCode());

            this.neighbors = new int[cellCount][];
            this.neighborDirs = new String[cellCount][];
            buildNeighborTables();

            this.scratchDistMy = new int[cellCount];
            this.scratchDistOpp = new int[cellCount];
            this.scratchBfsQueue = new int[cellCount];
            this.scratchDfsVisited = new boolean[cellCount];
            this.scratchDfsCand = new int[cellCount * 8];
            this.scratchDfsDegs = new int[cellCount * 8];

            this.oppPossible = new boolean[cellCount];
            if (start.oppStart != null) {
                int oppIdx = start.oppStart[0] * size + start.oppStart[1];
                oppPossible[oppIdx] = true;
                lastExactOppIdx = oppIdx;
            } else {
                Arrays.fill(oppPossible, true);
            }
        }

        private void buildNeighborTables() {
            for (int r = 0; r < size; r++) {
                for (int c = 0; c < size; c++) {
                    int idx = r * size + c;
                    List<Integer> nList = new ArrayList<>(8);
                    List<String> dList = new ArrayList<>(8);
                    for (String dir : BoardState.DIRECTIONS) {
                        int[] d = BoardState.delta(dir);
                        int nr = r + d[0];
                        int nc = c + d[1];
                        if (nr >= 0 && nr < size && nc >= 0 && nc < size) {
                            nList.add(nr * size + nc);
                            dList.add(dir);
                        }
                    }
                    neighbors[idx] = new int[nList.size()];
                    neighborDirs[idx] = new String[dList.size()];
                    for (int i = 0; i < nList.size(); i++) {
                        neighbors[idx][i] = nList.get(i);
                        neighborDirs[idx][i] = dList.get(i);
                    }
                }
            }
        }

        private void updateObservation(TurnState state) {
            BoardState board = state.board;
            int myIdx = state.pos[0] * size + state.pos[1];

            if (state.opp != null) {
                int oppIdx = state.opp[0] * size + state.opp[1];
                if (lastExactOppIdx >= 0
                    && (lastExactOppTurn < 0 || state.t == lastExactOppTurn + 1)) {
                    int[] nbrs = neighbors[lastExactOppIdx];
                    String[] dirs = neighborDirs[lastExactOppIdx];
                    for (int i = 0; i < nbrs.length; i++) {
                        if (nbrs[i] == oppIdx) {
                            opponentDirectionCounts.merge(dirs[i], 1, Integer::sum);
                            break;
                        }
                    }
                }
                Arrays.fill(oppPossible, false);
                oppPossible[oppIdx] = true;
                lastExactOppIdx = oppIdx;
                lastExactOppTurn = state.t;
            } else {
                int steps = lastProcessedTurn < 0 ? 0 : Math.max(1, state.t - lastProcessedTurn);
                steps = Math.min(steps, size);
                boolean blastJustHappened = prevPlacedBombIdx >= 0 && state.placed == null;

                for (int s = 0; s < steps; s++) {
                    boolean[] nextPossible = new boolean[cellCount];
                    for (int c = 0; c < cellCount; c++) {
                        if (!oppPossible[c]) {
                            continue;
                        }
                        // Opponent may stay on c after a collision or bomb placement, or step to a neighbor.
                        if (canOccupyHidden(board, c, myIdx, blastJustHappened)) {
                            nextPossible[c] = true;
                        }
                        for (int n : neighbors[c]) {
                            if (canOccupyHidden(board, n, myIdx, blastJustHappened)) {
                                nextPossible[n] = true;
                            }
                        }
                    }
                    System.arraycopy(nextPossible, 0, oppPossible, 0, cellCount);
                }

                // Any currently visible tile cannot contain a hidden opponent.
                int remaining = 0;
                for (int r = 0; r < size; r++) {
                    for (int c = 0; c < size; c++) {
                        int idx = r * size + c;
                        if (board.isVisible(r, c) || board.isObstacle(r, c) || board.isPlacedBomb(r, c)) {
                            oppPossible[idx] = false;
                        } else if (oppPossible[idx]) {
                            remaining++;
                        }
                    }
                }

                // Safe fallback if belief ever empties (e.g., after a reconnect).
                if (remaining == 0) {
                    for (int r = 0; r < size; r++) {
                        for (int c = 0; c < size; c++) {
                            int idx = r * size + c;
                            if (!board.isVisible(r, c) && !board.isBlocked(r, c) && idx != myIdx) {
                                oppPossible[idx] = true;
                            }
                        }
                    }
                }
            }

            lastProcessedTurn = state.t;
            prevPlacedBombIdx = (state.placed != null && state.placed.pos != null)
                ? state.placed.pos[0] * size + state.placed.pos[1]
                : -1;
        }

        private boolean canOccupyHidden(
            BoardState board,
            int cell,
            int myIdx,
            boolean blastJustHappened
        ) {
            if (cell == myIdx) {
                return false;
            }
            int r = cell / size;
            int c = cell % size;
            if (board.isObstacle(r, c) || board.isPlacedBomb(r, c)) {
                return false;
            }
            if (!board.isBlocked(r, c)) {
                return true;
            }
            // If an off-screen bomb just detonated, remembered trails inside its 3x3 may have been cleared.
            if (blastJustHappened && prevPlacedBombIdx >= 0) {
                int br = prevPlacedBombIdx / size;
                int bc = prevPlacedBombIdx % size;
                return Math.max(Math.abs(r - br), Math.abs(c - bc)) <= 1;
            }
            return false;
        }
    }

    private static String env(String key, String fallback) {
        String value = System.getenv(key);
        return value == null || value.isBlank() ? fallback : value;
    }

    private static int envInt(String key, int fallback) {
        String value = System.getenv(key);
        if (value == null || value.isBlank()) {
            return fallback;
        }
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException exception) {
            throw new IllegalArgumentException(key + " must be an integer: " + value, exception);
        }
    }
}