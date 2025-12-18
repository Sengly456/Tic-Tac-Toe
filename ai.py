# ai.py
# Improved AI for Tic-Tac-Toe (board-size aware)
# - Minimax with alpha-beta + memoization + heuristic
# - MCTS (selection, expansion, simulation, backprop) with time limit
# - Quantum-inspired move: softmax weighting + wave-collapse style pruning
#
# Author: Assistant (enhanced version)
# Date: 2025-11-26

from math import sqrt, log, exp
from random import randint, random, choice
from copy import deepcopy
import time
import functools

import game  # expects game.check_win(board) -> 'X'|'O'|'draw'|' '
# quantum grover (in-package)
try:
    import quantum
    _quantum_available = True
except Exception:
    quantum = None
    _quantum_available = False

# per-player tracking for hybrid mode
_player_used_grover = {}
_player_grover_move = {}
_last_mcts_iterations = None

# -------------------------
# Utility helpers
# -------------------------

def get_valid_moves(board):
    return [i for i, v in enumerate(board) if v == ' ']

def other(player):
    return 'O' if player == 'X' else 'X'

def board_key(board):
    return tuple(board)

# Simple heuristic evaluation for non-terminal leaf nodes.
# The goal: prefer center and more tokens and short lines.
# This is intentionally light-weight (fast) rather than perfect.
def evaluate_board_heuristic(board, player):
    opp = other(player)
    score = 0.0

    # size-aware center preference
    n2 = len(board)
    n = int(sqrt(n2)) if n2 > 0 else 0
    if n > 0 and n * n == n2:
        centers = []
        if n % 2 == 1:
            centers.append((n // 2) * n + (n // 2))
        else:
            # four central squares for even-sized boards
            mid1, mid2 = n // 2 - 1, n // 2
            centers.extend([
                mid1 * n + mid1,
                mid1 * n + mid2,
                mid2 * n + mid1,
                mid2 * n + mid2,
            ])

        for center_index in centers:
            if board[center_index] == player:
                score += 0.8
            elif board[center_index] == opp:
                score -= 0.8

    # token counts
    score += 0.5 * board.count(player)
    score -= 0.4 * board.count(opp)

    # adjacency: reward short connected groups for player, penalize for opponent
    # check neighbors (up/down/left/right)
    if n > 0 and n * n == n2:
        for i, v in enumerate(board):
            r, c = divmod(i, n)
            if v == player:
                for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < n and 0 <= nc < n:
                        if board[nr*n+nc] == player:
                            score += 0.25
            elif v == opp:
                for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < n and 0 <= nc < n:
                        if board[nr*n+nc] == opp:
                            score -= 0.22

    return score

# -------------------------
# Minimax with alpha-beta and memoization
# -------------------------

# Memoization cache for minimax (cleared per top-level call)
_minimax_cache = {}

def minimax_ab(board, player_id, depth, maximize, alpha=-float('inf'), beta=float('inf')):
    """
    Returns (best_move_index, score)
    - board: list of N entries (square board)
    - player_id: 'X' or 'O' (player about to move INTO the position)
    - depth: remaining depth (int)
    - maximize: boolean indicating whether this node is maximizing for player_id
    """
    winner = game.check_win(board)
    if winner == player_id:
        return None, 1000 + depth  # large positive for quick win
    if winner == other(player_id):
        return None, -1000 - depth
    if winner == "draw":
        return None, 0

    if depth == 0:
        # evaluate heuristic from perspective of player_id
        return None, evaluate_board_heuristic(board, player_id)

    key = (board_key(board), player_id, depth, maximize)
    if key in _minimax_cache:
        return _minimax_cache[key]

    best_move = None
    if maximize:
        value = -float('inf')
    else:
        value = float('inf')

    # Move ordering: try moves that look good by quick heuristic first
    legal = get_valid_moves(board)
    # quick ordering by shallow eval
    scored_moves = []
    for m in legal:
        board[m] = player_id
        sc = evaluate_board_heuristic(board, player_id)
        board[m] = ' '
        scored_moves.append((sc, m))
    # sort descending for maximizing (best first), ascending for minimizing
    scored_moves.sort(reverse=maximize)

    for _, i in scored_moves:
        board[i] = player_id
        _, child_score = minimax_ab(board, other(player_id), depth-1, not maximize, alpha, beta)
        board[i] = ' '

        # if child_score occasionally None, treat neutral
        if child_score is None:
            child_score = 0

        if maximize:
            if child_score > value:
                value = child_score
                best_move = i
            alpha = max(alpha, value)
        else:
            if child_score < value:
                value = child_score
                best_move = i
            beta = min(beta, value)

        if alpha >= beta:
            break

    _minimax_cache[key] = (best_move, value)
    return best_move, value

def ai_move_minimax(board, player_id, max_depth=5, debug=False):
    global _minimax_cache
    _minimax_cache = {}  # clear cache per top-level call
    move, score = minimax_ab(board, player_id, max_depth, True)
    if move is None:
        moves = get_valid_moves(board)
        move = choice(moves) if moves else randint(0, max(len(board) - 1, 0))
    board[move] = player_id
    if debug:
        print(f"[Minimax] move={move} score={score}")
    return move

# -------------------------
# MCTS implementation
# -------------------------

class MCTSNode:
    def __init__(self, board, to_move, parent=None, move=None):
        self.board = board  # board state at this node
        self.to_move = to_move  # player whose turn it is at this node
        self.parent = parent
        self.move = move  # move that led to this node (index)
        self.children = []
        self.untried_moves = get_valid_moves(board)
        self.visits = 0
        self.wins = 0.0  # wins measured relative to root_player

    def is_fully_expanded(self):
        return len(self.untried_moves) == 0

    def best_child_by_uct(self, c_param=1.41421356237):
        # choose child with max UCT
        best = None
        best_val = -float('inf')
        for child in self.children:
            if child.visits == 0:
                uct = float('inf')
            else:
                uct = (child.wins / child.visits) + c_param * sqrt(log(self.visits) / child.visits)
            if uct > best_val:
                best_val = uct
                best = child
        return best

def random_playout(board, to_move):
    # copy board and simulate random moves until terminal
    sim_board = board[:]  # already a shallow list copy
    player = to_move
    while True:
        winner = game.check_win(sim_board)
        if winner != ' ':
            return winner
        moves = get_valid_moves(sim_board)
        if not moves:
            return "draw"
        m = choice(moves)
        sim_board[m] = player
        player = other(player)

def mcts_select(node):
    while node.is_fully_expanded() and node.children:
        node = node.best_child_by_uct()
    return node

def mcts_expand(node):
    if node.untried_moves:
        m = node.untried_moves.pop()
        new_board = node.board[:]
        new_board[m] = node.to_move
        child = MCTSNode(new_board, other(node.to_move), parent=node, move=m)
        node.children.append(child)
        return child
    return node  # nothing to expand

def mcts_backpropagate(node, winner, root_player):
    # winner can be 'X','O','draw'
    while node is not None:
        node.visits += 1
        if winner == root_player:
            node.wins += 1
        elif winner == "draw":
            node.wins += 0.5  # treat draw as half win
        # else do not increment wins for root_player
        node = node.parent

def ai_move_mcts(board, player_id, time_limit=1.5, c_param=1.414, debug=False):
    """
    Run MCTS for time_limit seconds. Returns chosen move (applied to board).
    """
    root = MCTSNode(board[:], player_id, parent=None, move=None)
    root_player = player_id
    end_time = time.time() + time_limit

    # If there are no empty cells, return random
    if not root.untried_moves:
        moves = get_valid_moves(board)
        move = choice(moves) if moves else randint(0, max(len(board) - 1, 0))
        board[move] = player_id
        return move

    iterations = 0
    while time.time() < end_time:
        iterations += 1
        node = root
        # 1. Selection
        node = mcts_select(node)
        # 2. Expansion
        node = mcts_expand(node)
        # 3. Simulation
        winner = random_playout(node.board, node.to_move)
        # 4. Backprop
        mcts_backpropagate(node, winner, root_player)

    # choose best child by highest visit count
    best_child = max(root.children, key=lambda c: c.visits) if root.children else None
    if best_child is None or best_child.move is None:
        moves = get_valid_moves(board)
        move = choice(moves) if moves else randint(0, max(len(board) - 1, 0))
    else:
        move = best_child.move

    board[move] = player_id
    # record iterations for external logging
    global _last_mcts_iterations
    _last_mcts_iterations = iterations
    if debug:
        print(f"[MCTS] iterations={iterations}, children={len(root.children)}, chosen={move}")
    return move

# -------------------------
# Quantum-inspired move (softmax + wave-collapse)
# -------------------------

def softmax(scores, temperature=1.0):
    # numerically stable softmax
    if temperature <= 0:
        # degenerate case: pick argmax deterministically
        max_idx = max(range(len(scores)), key=lambda i: scores[i])
        probs = [0.0]*len(scores)
        probs[max_idx] = 1.0
        return probs
    max_s = max(scores)
    exps = [exp((s - max_s) / temperature) for s in scores]
    total = sum(exps)
    if total == 0:
        # fallback uniform
        return [1.0/len(scores)]*len(scores)
    return [e / total for e in exps]

def wave_collapse_filter(moves, probs, keep_fraction=0.5, min_keep=1):
    """
    Simple wave-collapse inspired pruning:
    - Remove the lowest-probability moves repeatedly until only a fraction remain.
    - keep_fraction: fraction of moves to retain each collapse step, in (0,1]
    - min_keep: minimum moves to keep (>=1)
    Returns filtered (moves, probs) with length >= min_keep.
    """
    assert 0 < keep_fraction <= 1.0
    indexed = list(enumerate(probs))
    current_moves = moves[:]
    current_probs = probs[:]
    target = max(min_keep, int(len(current_moves) * keep_fraction))
    # remove lowest until we reach target
    while len(current_moves) > target and len(current_moves) > min_keep:
        # find index of min prob and remove it
        min_idx = min(range(len(current_probs)), key=lambda i: current_probs[i])
        current_moves.pop(min_idx)
        current_probs.pop(min_idx)
        # re-normalize
        s = sum(current_probs)
        if s > 0:
            current_probs = [p/s for p in current_probs]
        else:
            # if zero, make uniform
            current_probs = [1.0/len(current_probs)]*len(current_probs)
        target = max(min_keep, int(len(moves) * keep_fraction))
    return current_moves, current_probs

def quantum_move(board, player_id, temperature=0.8, wave_keep_fraction=0.6, shallow_depth=3, randomness=0.0, debug=False):
    """
    Improved quantum-inspired move:
    - Evaluate each legal move using a shallow minimax (shallow_depth).
    - Convert scores to probabilities with softmax(temperature).
    - Optionally apply a 'wave collapse' filter to prune low-probability moves.
    - Sample according to resulting probabilities.
    - randomness in [0..1] blends with uniform distribution to increase unpredictability.

    Parameters:
    - temperature: lower -> more deterministic (argmax-like); higher -> more uniform.
    - wave_keep_fraction: fraction of moves to keep in wave collapse (0<<=1).
    - shallow_depth: depth for shallow minimax evaluation.
    - randomness: blend factor to mix with uniform probabilities (0.0 deterministic probabilistic, 1.0 fully uniform).
    """
    legal = get_valid_moves(board)
    if not legal:
        return randint(0, max(len(board) - 1, 0))

    # Evaluate each legal move
    scores = []
    for m in legal:
        board[m] = player_id
        # shallow minimax from opponent perspective; we want score in favor of player_id
        _, val = minimax_ab(board, other(player_id), shallow_depth, False)
        board[m] = ' '
        if val is None:
            val = 0.0
        scores.append(float(val))

    # convert to probabilities via softmax
    probs = softmax(scores, temperature=temperature)

    # apply randomness mixing with uniform distribution
    if randomness > 0:
        u = 1.0 / len(probs)
        probs = [(1-randomness)*p + randomness*u for p in probs]

    # wave-collapse style pruning: remove bottom moves until keep_fraction
    if 0 < wave_keep_fraction < 1.0:
        legal, probs = wave_collapse_filter(legal, probs, keep_fraction=wave_keep_fraction, min_keep=1)
    # final normalization
    s = sum(probs)
    if s > 0:
        probs = [p/s for p in probs]
    else:
        probs = [1.0/len(probs)]*len(probs)

    # sample according to probs
    r = random()
    acc = 0.0
    for m, p in zip(legal, probs):
        acc += p
        if r <= acc:
            return m
    return legal[-1]

def ai_move_quantum(board, player_id, **kwargs):
    move = quantum_move(board, player_id, **kwargs)
    board[move] = player_id
    return move

# -------------------------
# Unified ai_move wrapper
# -------------------------

def ai_move(board, player_id, algorithm, **kwargs):
    """
    Top-level wrapper to call selected algorithm.
    Shows timing information so you can SEE Quantum is faster.
    """

    start = time.time()   # ⬅ Start timing

    alg = algorithm.lower()
    if alg == "minimax":
        max_depth = kwargs.get("max_depth", 5)
        debug = kwargs.get("debug", False)
        move = ai_move_minimax(board, player_id, max_depth=max_depth, debug=debug)
        alg_name = "Minimax"

    elif alg == "mcts":
        time_limit = kwargs.get("time_limit", 1.5)
        c_param = kwargs.get("c_param", 1.414)
        debug = kwargs.get("debug", False)
        move = ai_move_mcts(board, player_id, time_limit=time_limit, c_param=c_param, debug=debug)
        alg_name = "MCTS"
    elif alg == "hybrid":
        # Hybrid: use Grover for the player's first move, then MCTS afterward.
        debug = kwargs.get("debug", False)
        time_limit = kwargs.get("time_limit", 1.5)
        # If player has no tokens on board, this is the first move for them
        if board.count(player_id) == 0:
            # attempt true Grover first-move
            try:
                move = quantum.grover_first_move(board, player_id,
                                                 top_k=kwargs.get('top_k', 3),
                                                 shots=kwargs.get('shots', 1024),
                                                 debug=debug)
                _player_used_grover[player_id] = True
                _player_grover_move[player_id] = move
                alg_name = "Hybrid"
            except Exception:
                # fallback to classical quantum-inspired move
                move = ai_move_quantum(board, player_id,
                                       temperature=kwargs.get('temperature', 0.8),
                                       wave_keep_fraction=kwargs.get('wave_keep_fraction', 0.6),
                                       shallow_depth=kwargs.get('shallow_depth', 3),
                                       randomness=kwargs.get('randomness', 0.03),
                                       debug=debug)
                alg_name = "Hybrid"
        else:
            # not first move => use MCTS
            move = ai_move_mcts(board, player_id, time_limit=time_limit, c_param=kwargs.get('c_param', 1.414), debug=kwargs.get('debug', False))
            alg_name = "MCTS"
    elif alg == "quantum":
        debug = kwargs.get("debug", False)
        temperature = kwargs.get("temperature", 0.8)
        wave_keep_fraction = kwargs.get("wave_keep_fraction", 0.6)
        shallow_depth = kwargs.get("shallow_depth", 3)
        randomness = kwargs.get("randomness", 0.03)

        move = ai_move_quantum(
            board,
            player_id,
            temperature=temperature,
            wave_keep_fraction=wave_keep_fraction,
            shallow_depth=shallow_depth,
            randomness=randomness,
            debug=debug
        )
        alg_name = "Quantum"

    else:
        moves = get_valid_moves(board)
        move = choice(moves) if moves else randint(0, max(len(board) - 1, 0))
        board[move] = player_id
        alg_name = "Random"

    end = time.time()   # ⬅ End timing

    # concise runtime logging (consistent format)
    elapsed = end - start
    label = alg_name
    tag = ""
    extra = ""

    # If MCTS, include iterations
    if alg_name == 'MCTS':
        if _last_mcts_iterations is not None:
            extra = f" iter={_last_mcts_iterations}"
    # If hybrid and grover used, tag subsequent MCTS runs
    if alg.lower() == 'hybrid':
        if board.count(player_id) == 0 and _player_used_grover.get(player_id):
            # grover just ran
            extra = f" move={_player_grover_move.get(player_id)}"
        elif _player_used_grover.get(player_id) and alg_name == 'MCTS':
            tag = "(hybrid)"

    # final single-line log
    if tag:
        # place tag immediately after label, no space per request
        print(f"[{player_id}][{label}]{tag} t={elapsed:.4f}s{extra}")
    else:
        print(f"[{player_id}][{label}] t={elapsed:.4f}s{extra}")

    return move
