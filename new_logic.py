import os
import chess.engine
import numpy as np
import tensorflow as tf
from collections import deque
from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ===== CONFIGURATION =====
STOCKFISH_PATH = r"C:\Users\Raghava\Downloads\stockfish-windows-x86-64-avx2\stockfish\stockfish-windows-x86-64-avx2.exe"
MAGNUS_MODEL_PATH = r"chess_outcome_model.h5"
FINAL_MODEL = "magnus_master_agent.h5"

PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, 
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
}

CURRICULUM_PHASES = {
    "PHASE_1_PIECE_MASTERY": {
        "stages": [
            {"name": "Pawn Control", "focus": "pawn", "opp": "random", "games": 1000, "max_moves": 40},
            {"name": "Knight Forks", "focus": "knight", "opp": "random", "games": 1200, "max_moves": 50},
            {"name": "Bishop Pairs", "focus": "bishop", "opp": "random", "games": 1200, "max_moves": 50},
            {"name": "Rook Files", "focus": "rook", "opp": "random_weak", "games": 1500, "max_moves": 60},
            {"name": "Queen Power", "focus": "queen", "opp": "random", "games": 1500, "max_moves": 60},
        ]
    },
    "PHASE_2_CHESS_UNDERSTANDING": {
        "stages": [
            {"name": "Opening Principles", "opp": "stockfish_lv1", "games": 2000, "max_moves": 70},
            {"name": "Middlegame Tactics", "opp": "self", "games": 2500, "max_moves": 80},
            {"name": "Endgame Technique", "opp": "stockfish_lv2", "games": 2000, "max_moves": 80},
        ]
    },
    "PHASE_3_WIN_MAGNUS": {
        "stages": [
            {"name": "Stockfish Crusher", "opp": "stockfish_lv4", "games": 2000, "max_moves": 80},
            {"name": "Magnus Imitation", "opp": "magnus_medium", "games": 2500, "max_moves": 90},
            {"name": "Magnus Mastery", "opp": "magnus_hard", "games": 3000, "max_moves": 100},
        ]
    }
}


# ===== MOVE MAPPER =====
class MoveMapper:
    def encode(self, move):
        return hash(str(move)) % 4672
    
    def decode(self, idx):
        return chess.Move.from_uci("e2e4")


# ===== BOARD ENCODING =====
def encode_board(board):
    state = np.zeros((8, 8, 17), dtype=np.float32)
    piece_idx = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, 
                 chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}
    
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            row, col = divmod(square, 8)
            plane = piece_idx[piece.piece_type] + (6 if piece.color == chess.BLACK else 0)
            state[row, col, plane] = 1.0
    
    # Metadata planes
    state[:, :, 12] = 1.0 if board.turn == chess.WHITE else 0.0
    state[:, :, 13] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    state[:, :, 14] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    state[:, :, 15] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    state[:, :, 16] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    
    return state


def get_legal_mask(board, move_mapper):
    mask = np.zeros(4672)
    for move in board.legal_moves:
        mask[move_mapper.encode(move)] = 1.0
    return mask


# ===== REWARD COMPUTATION =====
def compute_reward(prev_board, move, new_board, phase="logic", focus=None):
    # Terminal states
    if new_board.is_checkmate():
        return 200 if new_board.turn == chess.BLACK else -200
    if new_board.is_stalemate():
        return -50
    
    # Material difference
    reward = 0.0
    m_before = sum(PIECE_VALUES.get(p.piece_type, 0) * (1 if p.color == chess.WHITE else -1)
                   for p in prev_board.piece_map().values())
    m_after = sum(PIECE_VALUES.get(p.piece_type, 0) * (1 if p.color == chess.WHITE else -1)
                  for p in new_board.piece_map().values())
    reward += (m_after - m_before) * 5.0
    
    # Phase-specific bonuses
    if phase == "piece_mastery" and focus:
        if focus == "pawn" and new_board.pawns(chess.WHITE) > prev_board.pawns(chess.WHITE):
            reward += 10
        elif focus == "knight" and new_board.is_attacked_by(chess.WHITE, new_board.king(chess.BLACK)):
            reward += 8
        elif focus == "bishop" and new_board.bishops(chess.WHITE) >= 2:
            reward += 6
        elif focus == "rook" and new_board.rooks(chess.WHITE) > 0:
            reward += 7
        elif focus == "queen" and new_board.is_check():
            reward += 12
    
    if phase == "chess_understanding":
        reward += 4.0 if new_board.is_check() else 0.0
        reward += 3.0 if new_board.fen().count('K') == 1 else 0.0
    
    if phase == "win_magnus":
        reward += 6.0 if new_board.is_check() else 0.0
        reward += 5.0 if new_board.is_attacked_by(chess.WHITE, new_board.king(chess.BLACK)) else 0.0
    
    return reward + 0.05


# ===== OPPONENT LOGIC =====
def get_opponent_move(board, opponent_mode, agent, magnus_model, engine, move_mapper):
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None
    
    # Random opponent
    if opponent_mode in ["random", "random_weak"]:
        return np.random.choice(legal_moves)
    
    # Self-play
    if opponent_mode == "self":
        try:
            policy, _ = agent.predict(board)
            mask = get_legal_mask(board, move_mapper)
            policy[0] *= mask
            if policy[0].sum() > 0:
                policy[0] /= policy[0].sum()
            best_idx = np.argmax(policy[0])
            for move in legal_moves:
                if move_mapper.encode(move) == best_idx:
                    return move
        except:
            pass
    
    # Magnus model
    if "magnus" in opponent_mode and magnus_model:
        try:
            policy, _ = magnus_model.predict(np.expand_dims(encode_board(board), 0), verbose=0)
            mask = get_legal_mask(board, move_mapper)
            policy[0] *= mask
            
            temp = 1.0 if "easy" in opponent_mode else 0.7 if "medium" in opponent_mode else 0.4
            policy[0] = np.exp(np.log(policy[0] + 1e-8) / temp)
            policy[0] /= policy[0].sum()
            
            best_idx = np.argmax(policy[0])
            for move in legal_moves:
                if move_mapper.encode(move) == best_idx:
                    return move
        except:
            pass
    
    # Stockfish
    if "stockfish" in opponent_mode and engine:
        try:
            level = int(opponent_mode.split("lv")[1]) + 1
            result = engine.play(board, chess.engine.Limit(depth=level, time=0.2))
            if result.move in legal_moves:
                return result.move
        except:
            pass
    
    return np.random.choice(legal_moves)


# ===== NEURAL NETWORK =====
def build_network():
    inputs = layers.Input(shape=(8, 8, 17))
    x = layers.Conv2D(96, 3, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(96, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Policy head
    policy = layers.Flatten()(x)
    policy = layers.Dense(512, 'relu')(policy)
    policy = layers.Dropout(0.3)(policy)
    policy = layers.Dense(4672, 'softmax', name='policy')(policy)
    
    # Value head
    value = layers.GlobalAveragePooling2D()(x)
    value = layers.Dense(128, 'relu')(value)
    value = layers.Dense(1, 'tanh', name='value')(value)
    
    return models.Model(inputs, [policy, value])


# ===== AGENT =====
class MasterAgent:
    def __init__(self, move_mapper):
        self.policy_net = build_network()
        self.policy_net.compile(
            optimizer=Adam(0.001),
            loss={'policy': 'categorical_crossentropy', 'value': 'mse'}
        )
        self.epsilon = 0.7
        self.replay_buffer = deque(maxlen=100000)
        self.phase = "piece_mastery"
        self.move_mapper = move_mapper
        print("✅ Master Agent ready")

    def predict(self, board):
        return self.policy_net.predict(np.expand_dims(encode_board(board), 0), verbose=0)
    
    def select_move(self, board, training=True):
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None
        
        if training and np.random.random() < self.epsilon:
            return np.random.choice(legal_moves)
        
        try:
            policy, _ = self.predict(board)
            mask = get_legal_mask(board, self.move_mapper)
            policy[0] *= mask
            if policy[0].sum() > 0:
                policy[0] /= policy[0].sum()
            best_idx = np.argmax(policy[0])
            for move in legal_moves:
                if self.move_mapper.encode(move) == best_idx:
                    return move
        except:
            pass
        
        return np.random.choice(legal_moves)

    def store(self, state, policy_target, value_target):
        self.replay_buffer.append((state, policy_target, value_target))
    
    def train(self):
        if len(self.replay_buffer) < 128:
            return
        
        idxs = np.random.choice(len(self.replay_buffer), 128, replace=False)
        batch = [self.replay_buffer[i] for i in idxs]
        
        states = np.array([e[0] for e in batch])
        policies = np.array([e[1] for e in batch])
        values = np.array([[e[2]] for e in batch])
        
        self.policy_net.fit(
            states,
            {'policy': policies, 'value': values},
            batch_size=64,
            epochs=1,
            verbose=0
        )
    
    def update_epsilon(self):
        self.epsilon = max(0.05, self.epsilon * 0.999)
    
    def save(self, path):
        self.policy_net.save(path + ".h5")
        print(f"✓ Saved {path}.h5")


# ===== MAIN TRAINING LOOP =====
def run_master_curriculum():
    # Initialize components
    move_mapper = MoveMapper()
    agent = MasterAgent(move_mapper)
    
    # Load external models
    try:
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    except:
        engine = None
        print("⚠️ Stockfish not found")
    
    try:
        magnus_model = load_model(MAGNUS_MODEL_PATH, compile=False) if os.path.exists(MAGNUS_MODEL_PATH) else None
    except:
        magnus_model = None
        print("⚠️ Magnus model not found")
    
    print("\n" + "="*90)
    print("🎯 3-PHASE CHESS MASTERY CURRICULUM")
    print("="*90)
    
    total_games = 0
    
    for phase_name, phase_data in CURRICULUM_PHASES.items():
        agent.phase = phase_name.split("_")[1].lower()
        print(f"\n{'='*70}\n🚀 {phase_name.upper()}\n{'='*70}")
        
        phase_total_games, phase_wins = 0, 0
        
        for stage_idx, stage in enumerate(phase_data["stages"]):
            opponent_mode = stage["opp"]
            
            print(f"\n🔥 STAGE {stage_idx+1}/{len(phase_data['stages'])}: {stage['name']}")
            print(f"   {stage['games']:,} games | Focus: {stage.get('focus', 'full_game')}")
            
            stage_stats = {'wins': 0, 'draws': 0, 'losses': 0}
            
            for g in range(stage['games']):
                board = chess.Board()
                states, rewards, moves = [], [], []
                move_count = 0
                
                while not board.is_game_over() and move_count < stage['max_moves']:
                    if board.turn == chess.WHITE:
                        prev = board.copy()
                        move = agent.select_move(board, True)
                        
                        if move and move in board.legal_moves:
                            board.push(move)
                            reward = compute_reward(prev, move, board, agent.phase, stage.get('focus'))
                            states.append(encode_board(prev))
                            rewards.append(reward)
                            moves.append(move)
                        else:
                            rewards.append(-2.0)
                    else:
                        opp_move = get_opponent_move(board, opponent_mode, agent, magnus_model, engine, move_mapper)
                        if opp_move:
                            board.push(opp_move)
                    
                    move_count += 1
                
                # Game outcome
                result = board.result()
                outcome = 100 if result == "1-0" else -100 if result == "0-1" else 0
                
                if result == "1-0":
                    stage_stats['wins'] += 1
                    phase_wins += 1
                elif result == "0-1":
                    stage_stats['losses'] += 1
                else:
                    stage_stats['draws'] += 1
                
                # Backpropagation
                returns = []
                G = outcome
                for r in reversed(rewards):
                    G = r + 0.99 * G
                    returns.insert(0, G)
                
                for state, move, ret in zip(states, moves, returns):
                    policy_target = np.zeros(4672)
                    policy_target[move_mapper.encode(move)] = 1.0
                    agent.store(state, policy_target, ret)
                
                # Training
                for _ in range(15):
                    agent.train()
                agent.update_epsilon()
                
                # Progress logging
                if (g + 1) % 100 == 0 or g == stage['games'] - 1:
                    win_rate = stage_stats['wins'] / (g + 1) * 100
                    print(f"    Game {g+1:4d}: {result} | {win_rate:5.1f}% | ε:{agent.epsilon:.3f}")
            
            agent.save(f"{phase_name}_S{stage_idx+1}")
            phase_total_games += stage['games']
        
        print(f"\n✅ {phase_name}: {phase_wins}/{phase_total_games} wins ({phase_wins/phase_total_games*100:.1f}%)")
        agent.save(phase_name)
        total_games += phase_total_games
    
    agent.save(FINAL_MODEL)
    print(f"\n🏆 MAGNUS MASTER READY: {FINAL_MODEL} | Total: {total_games:,} games")
    
    if engine:
        engine.quit()


if __name__ == "__main__":
    run_master_curriculum()