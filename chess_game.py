import os
import math
import time
import pygame
import chess
from stockfish import Stockfish

# ---------- CONFIG ----------
WINDOW_W, WINDOW_H = 900, 640
BOARD_SIZE = 640
SQ = BOARD_SIZE // 8
SIDEBAR_W = WINDOW_W - BOARD_SIZE

STOCKFISH_PATH = r"C:\Users\Raghava\Downloads\stockfish-windows-x86-64-avx2\stockfish\stockfish-windows-x86-64-avx2.exe"

BG_DARK  = (119,148,85)
BG_LIGHT = (235,235,208)
HILITE   = (186,202,68)
LAST_SRC_CLR = (255,240,105,110)
LAST_DST_CLR = (255,210,60,130)

PANEL = (18,22,28)
TEXT = (230,235,240)
ACCENT = (64,160,255)

ARROW_COLORS = [(255,165,0),(64,160,255),(140,200,120)]
ARROW_WIDTH = max(4, SQ//10)
ARROW_HEAD  = max(12, SQ//5)
ARROW_PULSE_PERIOD = 1.6
REANALYZE_AFTER_MOVE = 0.15

pygame.init()
screen = pygame.display.set_mode((WINDOW_W,WINDOW_H))
pygame.display.set_caption("Chess — Engine UI + Move History")
clock = pygame.time.Clock()
fps = 60

try:
    sf = Stockfish(path=STOCKFISH_PATH, depth=15, parameters={"Threads":2,"Minimum Thinking Time":30})
    engine_ok = True
except:
    engine_ok = False

PIECE_IMAGES = {}
UNICODE_MAP = {"P":"♙","N":"♘","B":"♗","R":"♖","Q":"♕","K":"♔","p":"♟","n":"♞","b":"♝","r":"♜","q":"♛","k":"♚"}

def has_images():
    names = ["wP","wN","wB","wR","wQ","wK","bP","bN","bB","bR","bQ","bK"]
    return all(os.path.exists(os.path.join("images",f"{n}.png")) for n in names)

def load_piece_images():
    if not has_images():
        return False
    for c in ("w","b"):
        for p in ("P","N","B","R","Q","K"):
            img = pygame.image.load(os.path.join("images",f"{c}{p}.png")).convert_alpha()
            PIECE_IMAGES[f"{c}{p}"]=pygame.transform.smoothscale(img,(SQ,SQ))
    return True

USING_IMAGES = load_piece_images()
unicode_font = pygame.font.SysFont("Segoe UI Symbol",int(SQ*0.85),bold=True)
ui_font      = pygame.font.SysFont("Segoe UI",20)
ui_small     = pygame.font.SysFont("Segoe UI",16)

def draw_board():
    for r in range(8):
        for c in range(8):
            pygame.draw.rect(screen, BG_LIGHT if (r+c)%2==0 else BG_DARK, pygame.Rect(c*SQ,r*SQ,SQ,SQ))

def draw_piece_at(piece,file,rank):
    x,y = file*SQ, rank*SQ
    if USING_IMAGES:
        key = ("w" if piece.color==chess.WHITE else "b")+piece.symbol().upper()
        screen.blit(PIECE_IMAGES[key],(x,y))
    else:
        glyph = unicode_font.render(UNICODE_MAP[piece.symbol()],True,(20,20,20))
        gx,gy=glyph.get_size()
        screen.blit(glyph,(x+(SQ-gx)//2,y+(SQ-gy)//2))

def draw_pieces(board):
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc:
            f = chess.square_file(sq)
            r = 7 - chess.square_rank(sq)
            draw_piece_at(pc,f,r)

def highlight_overlay(sq,rgba):
    f,r = chess.square_file(sq), 7-chess.square_rank(sq)
    overlay = pygame.Surface((SQ,SQ),pygame.SRCALPHA)
    overlay.fill(rgba)
    screen.blit(overlay,(f*SQ,r*SQ))

def highlight_border(sq):
    f,r = chess.square_file(sq), 7-chess.square_rank(sq)
    pygame.draw.rect(screen,HILITE,(f*SQ,r*SQ,SQ,SQ),width=6)

def pos_to_square(mx,my):
    if mx>=BOARD_SIZE or my>=BOARD_SIZE:
        return None
    return chess.square(mx//SQ,7-(my//SQ))

def try_move(board,src,dst):
    move = chess.Move(src,dst)
    if move in board.legal_moves:
        board.push(move); return True
    for promo in (chess.QUEEN,chess.ROOK,chess.BISHOP,chess.KNIGHT):
        move = chess.Move(src,dst,promotion=promo)
        if move in board.legal_moves:
            board.push(move); return True
    return False

def stockfish_top3(board):
    if not engine_ok: return []
    sf.set_fen_position(board.fen())
    return sf.get_top_moves(3) or []

def stockfish_best(board):
    if not engine_ok: return None
    sf.set_fen_position(board.fen())
    try: return sf.get_best_move()
    except: return None

def sq_center(sq):
    f,r=chess.square_file(sq),7-chess.square_rank(sq)
    return (f*SQ+SQ//2,r*SQ+SQ//2)

def draw_arrow(src,dst,color,alpha=200):
    x1,y1=sq_center(src); x2,y2=sq_center(dst)
    dx,dy=x2-x1,y2-y1
    L=math.hypot(dx,dy) or 1
    ux,uy=dx/L,dy/L
    x2L,y2L=x2-ux*ARROW_HEAD,y2-uy*ARROW_HEAD

    surf=pygame.Surface((WINDOW_W,WINDOW_H),pygame.SRCALPHA)
    pygame.draw.line(surf,(*color,alpha),(x1,y1),(x2L,y2L),ARROW_WIDTH)

    left=(-uy,ux); right=(uy,-ux)
    p1=(x2,y2)
    p2=(x2L+left[0]*ARROW_HEAD*0.6,y2L+left[1]*ARROW_HEAD*0.6)
    p3=(x2L+right[0]*ARROW_HEAD*0.6,y2L+right[1]*ARROW_HEAD*0.6)
    pygame.draw.polygon(surf,(*color,alpha),(p1,p2,p3))
    screen.blit(surf,(0,0))

def pulse_alpha(start):
    t=time.time()-start
    return 110+int(80*math.sin((2*math.pi/ARROW_PULSE_PERIOD)*t))

def format_history(board):
    """Return list of strings like: '1. e4    e5'"""
    moves=[]
    temp=chess.Board()
    for mv in board.move_stack:
        moves.append(temp.san(mv))
        temp.push(mv)
    formatted=[]
    for i in range(0,len(moves),2):
        m1=moves[i]
        m2=moves[i+1] if i+1<len(moves) else ""
        formatted.append(f"{i//2+1}. {m1:<6} {m2}")
    return formatted

def draw_sidebar(best3,history,side_to_move):
    pygame.draw.rect(screen,PANEL,(BOARD_SIZE,0,SIDEBAR_W,WINDOW_H))
    x,y=BOARD_SIZE+14,14
    screen.blit(ui_font.render("Engine Suggestions",True,ACCENT),(x,y)); y+=30
    screen.blit(ui_font.render(f"To move: {'White' if side_to_move else 'Black'}",True,TEXT),(x,y)); y+=30

    for i,mv in enumerate(best3[:3],1):
        txt=f"{i}. {mv['Move']} ({mv.get('Centipawn','')})"
        screen.blit(ui_small.render(txt,True,TEXT),(x,y)); y+=20

    y+=15
    screen.blit(ui_font.render("Move History",True,ACCENT),(x,y)); y+=28

    for line in history[-20:]:  # show last ~10 move pairs
        screen.blit(ui_small.render(line,True,TEXT),(x,y))
        y+=18

def main():
    board=chess.Board()
    selected=None; legal=[]
    last_src=last_dst=None
    arrows=[]; arrows_start=0; arrows_ready=time.time()

    running=True
    while running:
        for ev in pygame.event.get():
            if ev.type==pygame.QUIT: running=False
            elif ev.type==pygame.KEYDOWN and ev.key==pygame.K_ESCAPE: running=False
            elif ev.type==pygame.KEYDOWN and ev.key==pygame.K_r:
                board.reset(); selected=None; legal=[]; last_src=last_dst=None
                arrows=[]; arrows_ready=time.time()+REANALYZE_AFTER_MOVE
            elif ev.type==pygame.MOUSEBUTTONDOWN and ev.button==1:
                sq=pos_to_square(*pygame.mouse.get_pos())
                if sq is None:
                    selected=None; legal=[]
                else:
                    if selected is None:
                        pc=board.piece_at(sq)
                        if pc and pc.color==board.turn:
                            selected=sq
                            legal=[m.to_square for m in board.legal_moves if m.from_square==sq]
                    else:
                        if try_move(board,selected,sq):
                            mv=board.move_stack[-1]
                            last_src,last_dst=mv.from_square,mv.to_square
                            if not board.is_game_over():
                                best=stockfish_best(board)
                                if best:
                                    em=chess.Move.from_uci(best)
                                    board.push_uci(best)
                                    last_src,last_dst=em.from_square,em.to_square
                            arrows=[]; arrows_ready=time.time()+REANALYZE_AFTER_MOVE
                            arrows_start=time.time()
                        selected=None; legal=[]

        draw_board()

        if last_src!=None:
            highlight_overlay(last_src,LAST_SRC_CLR)
            highlight_overlay(last_dst,LAST_DST_CLR)

        if selected!=None:
            highlight_border(selected)
            for t in legal: highlight_border(t)

        draw_pieces(board)

        now=time.time()
        if engine_ok and now>=arrows_ready and not board.is_game_over():
            if not arrows:
                arrows = stockfish_top3(board)
                arrows_start=time.time()
            for i,m in enumerate(arrows[:3]):
                move = chess.Move.from_uci(m["Move"])
                draw_arrow(move.from_square,move.to_square,ARROW_COLORS[i],pulse_alpha(arrows_start))

        draw_sidebar(arrows,format_history(board),board.turn==chess.WHITE)

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()

if __name__=="__main__":
    main()
