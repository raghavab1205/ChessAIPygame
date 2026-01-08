import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks # type: ignore
import chess
import chess.pgn
import pandas as pd
from pathlib import Path
import random

BOARD_PLANES = 14
MOVE_SPACE = 4672

# --- Model Definition ---

def residual_block(x, filters=64, kernel_size=3):
    shortcut = x
    x = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding='same', use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x

def build_magnus_policy_model():
    inputs = layers.Input(shape=(8, 8, BOARD_PLANES))
    x = layers.Conv2D(64, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    for _ in range(4):
        x = residual_block(x, 64)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dense(256, activation='relu')(x)
    policy_logits = layers.Dense(MOVE_SPACE)(x)
    policy_out = layers.Activation('softmax')(policy_logits)
    model = models.Model(inputs=inputs, outputs=policy_out)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# --- Board Encoding ---

def encode_board_with_features(board: chess.Board, phase: str, material_eval: float, castling: str) -> np.ndarray:
    planes = np.zeros((8, 8, BOARD_PLANES), dtype=np.float32)
    piece_map = board.piece_map()
    piece_to_plane = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
                     chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}
    for square, piece in piece_map.items():
        color_offset = 0 if piece.color == chess.WHITE else 6
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)
        planes[row, col, piece_to_plane[piece.piece_type] + color_offset] = 1
    
    planes[:, :, 12] = 1 if board.turn == chess.WHITE else 0
    
    # Instead of simple castling flag plane, encode castling rights more elaborately as plane 13:
    # For example: 1 if kingside castling available for side to move, else 0
    if board.turn == chess.WHITE:
        planes[:, :, 13] = 1 if 'K' in castling else 0
    else:
        planes[:, :, 13] = 1 if 'k' in castling else 0

    # Optionally: You can extend input features and network input to include phase and material_eval if needed
    
    return planes

# --- Move Encoding ---

class MoveMapper:
    def __init__(self):
        self.size = 4672
        self.mapping = {}
        self.reverse = {}
        idx = 0
        for from_sq in range(64):
            for to_sq in range(64):
                if from_sq != to_sq:
                    self.mapping[(from_sq, to_sq, None)] = idx
                    self.reverse[idx] = (from_sq, to_sq, None)
                    idx += 1
        # Promotions
        for from_sq in range(64):
            rank = chess.square_rank(from_sq)
            for to_sq in range(64):
                to_rank = chess.square_rank(to_sq)
                for promo in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
                    if ((rank == 6 and to_rank == 7) or (rank == 1 and to_rank == 0)):
                        if from_sq != to_sq and idx < self.size:
                            self.mapping[(from_sq, to_sq, promo)] = idx
                            self.reverse[idx] = (from_sq, to_sq, promo)
                            idx += 1

    def encode(self, move):
        key = (move.from_square, move.to_square, move.promotion)
        if key not in self.mapping:
            print(f"Warning: Move {move} not in mapping, returning 0")
            return 0
        return self.mapping[key]

    def decode(self, idx):
        if idx not in self.reverse:
            return None
        from_sq, to_sq, promo = self.reverse[idx]
        return chess.Move(from_sq, to_sq, promotion=promo)

move_mapper = MoveMapper()  # Use your RLagent's MoveMapper for consistency

def move_to_index(move: chess.Move) -> int:
    return move_mapper.encode(move)

def index_to_move(idx: int) -> chess.Move | None:
    return move_mapper.decode(idx)

# --- Data Preparation ---

def extract_positions_from_pgn(pgn_path, limit_games=None):
    positions = []
    with open(pgn_path, encoding="utf-8") as f:
        count = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            if "Carlsen" not in white and "Carlsen" not in black:
                continue

            board = game.board()
            for node in game.mainline():
                move = node.move
                # Check side to move and if Magnus is playing on that side
                stm = board.turn
                carlsen_turn = (stm == chess.WHITE and "Carlsen" in white) or (stm == chess.BLACK and "Carlsen" in black)
                if carlsen_turn:
                    # use encode_board_with_features with defaults for phase/material/castling
                    phase = "opening"
                    material_eval = 0.0
                    castling_rights = ""
                    if board.has_kingside_castling_rights(chess.WHITE):
                        castling_rights += 'K'
                    if board.has_queenside_castling_rights(chess.WHITE):
                        castling_rights += 'Q'
                    if board.has_kingside_castling_rights(chess.BLACK):
                        castling_rights += 'k'
                    if board.has_queenside_castling_rights(chess.BLACK):
                        castling_rights += 'q'
                    positions.append(
                        (encode_board_with_features(board, phase, material_eval, castling_rights), move_to_index(move))
                    )
                board.push(move)

            count += 1
            if limit_games and count >= limit_games:
                break

    print(f"Loaded {len(positions)} positions from PGN.")
    return positions

def parse_fen_csv_to_positions(csv_path: str):
    df = pd.read_csv(csv_path)
    positions = []
    for _, row in df.iterrows():
        try:
            board = chess.Board(row['fen'])
            move = chess.Move.from_uci(str(row['next_uci']))
            if move in board.legal_moves:
                phase = row['phase'].lower() if 'phase' in row else 'opening'
                material_eval = float(row['material_eval']) if 'material_eval' in row else 0.0
                castling = row['castling'] if 'castling' in row else ''
                bt = encode_board_with_features(board, phase, material_eval, castling)
                mi = move_to_index(move)
                positions.append((bt, mi))
        except Exception as e:
            # Optionally log errors
            continue
    return positions


def make_tf_dataset(positions, batch_size=128, shuffle=True):
    boards = np.stack([b for b, _ in positions])
    labels = np.array([m for _, m in positions])
    ds = tf.data.Dataset.from_tensor_slices((boards, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(boards))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# --- Training ---

def train_magnus_model(
    pgn_path: str,
    fen_csv_path: str,
    model_save_path: str,
    limit_games=None,
    epochs=50,
    batch_size=256
):
    print("Loading PGN data ...")
    pgn_positions = extract_positions_from_pgn(pgn_path, limit_games)
    print(f"Loaded {len(pgn_positions)} positions from PGN.")

    print("Loading FEN next move CSV ...")
    fen_positions = parse_fen_csv_to_positions(fen_csv_path)
    print(f"Loaded {len(fen_positions)} positions from CSV.")

    all_positions = pgn_positions + fen_positions
    random.shuffle(all_positions)

    split = int(0.9 * len(all_positions))
    train_positions = all_positions[:split]
    val_positions = all_positions[split:]

    train_ds = make_tf_dataset(train_positions, batch_size=batch_size, shuffle=True)
    val_ds = make_tf_dataset(val_positions, batch_size=batch_size, shuffle=False)

    model = build_magnus_policy_model()

    callbacks_list = [
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1, min_lr=1e-6),
        callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose = 1),
        callbacks.ModelCheckpoint(model_save_path, save_best_only=True)
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks_list)
    print("Training complete. Model saved to", model_save_path)
    return model, history

if __name__ == "__main__":
    # Example usage - replace paths as appropriate
    pgn_path = r"RL model\data\Carlsen.pgn"
    fen_csv_path = r"RL model\data\fen_nextmove_features.csv"
    model_save_path = "magnus_policy_best.h5"

    train_magnus_model(pgn_path, fen_csv_path, model_save_path)
