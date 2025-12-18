import tkinter as tk
from tkinter import messagebox

import ai
import game


class TicTacToeGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("5x5 Tic-Tac-Toe")

        self.board = [' ' for _ in range(25)]
        self.turn = 'X'

        # Top controls: mode and algorithms
        control_frame = tk.Frame(master)
        control_frame.pack(pady=10)

        tk.Label(control_frame, text="Mode:").grid(row=0, column=0, padx=5)
        self.mode_var = tk.StringVar(value="human_vs_ai")
        tk.Radiobutton(control_frame, text="Human vs AI", variable=self.mode_var,
                       value="human_vs_ai").grid(row=0, column=1, padx=5)
        tk.Radiobutton(control_frame, text="Human vs Human", variable=self.mode_var,
                       value="human_vs_human").grid(row=0, column=2, padx=5)
        tk.Radiobutton(control_frame, text="AI vs AI", variable=self.mode_var,
                       value="ai_vs_ai").grid(row=0, column=3, padx=5)

        tk.Label(control_frame, text="AI X Algorithm:").grid(row=1, column=0, padx=5, pady=(5, 0))
        self.algorithm_var = tk.StringVar(value="minimax")
        tk.OptionMenu(control_frame, self.algorithm_var,
                  "minimax", "mcts", "hybrid").grid(row=1, column=1, pady=(5, 0))

        tk.Label(control_frame, text="AI O Algorithm:").grid(row=1, column=2, padx=5, pady=(5, 0))
        self.algorithm2_var = tk.StringVar(value="minimax")
        tk.OptionMenu(control_frame, self.algorithm2_var,
                  "minimax", "mcts", "hybrid").grid(row=1, column=3, pady=(5, 0))

        # Board buttons
        board_frame = tk.Frame(master)
        board_frame.pack(pady=10)
        self.buttons = []
        for r in range(5):
            for c in range(5):
                index = r * 5 + c
                btn = tk.Button(board_frame, text=" ", width=4, height=2,
                                 font=("Helvetica", 16),
                                 command=lambda idx=index: self.handle_click(idx))
                btn.grid(row=r, column=c, padx=3, pady=3)
                self.buttons.append(btn)

        # Status and reset
        status_frame = tk.Frame(master)
        status_frame.pack(pady=10)

        self.status_label = tk.Label(status_frame, text="X's turn")
        self.status_label.pack(side=tk.LEFT, padx=10)

        reset_btn = tk.Button(status_frame, text="Reset", command=self.reset_board)
        reset_btn.pack(side=tk.RIGHT, padx=10)

    def reset_board(self):
        self.board = [' ' for _ in range(25)]
        self.turn = 'X'
        for btn in self.buttons:
            btn.config(text=' ', state=tk.NORMAL)
        self.status_label.config(text="X's turn")

        # If AI vs AI mode, immediately start automatic play
        if self.mode_var.get() == "ai_vs_ai":
            self.master.after(300, self.ai_move)

    def handle_click(self, index):
        # In AI vs AI mode, ignore human clicks
        if self.mode_var.get() == "ai_vs_ai":
            return

        if self.board[index] != ' ':
            return

        # Human move
        self.board[index] = self.turn
        self.update_buttons()

        winner = game.check_win(self.board)
        if self.check_game_over(winner):
            return

        # Switch turn
        self.turn = 'O' if self.turn == 'X' else 'X'
        self.status_label.config(text=f"{self.turn}'s turn")

        # AI move if mode is human vs AI and it's AI's turn
        if self.mode_var.get() == "human_vs_ai" and self.turn == 'O':
            self.master.after(200, self.ai_move)

    def ai_move(self):
        # Let AI modify the board in-place
        if self.mode_var.get() == "ai_vs_ai":
            # X uses algorithm_var, O uses algorithm2_var
            algorithm = self.algorithm_var.get() if self.turn == 'X' else self.algorithm2_var.get()
        elif self.mode_var.get() == "human_vs_ai":
            # In human_vs_ai the human plays X by default, AI plays O.
            # Use algorithm2_var for the AI (O) and algorithm_var if AI were X.
            algorithm = self.algorithm2_var.get() if self.turn == 'O' else self.algorithm_var.get()
        else:
            algorithm = self.algorithm_var.get()
        ai.ai_move(self.board, self.turn, algorithm)
        self.update_buttons()

        winner = game.check_win(self.board)
        if self.check_game_over(winner):
            return

        self.turn = 'O' if self.turn == 'X' else 'X'
        self.status_label.config(text=f"{self.turn}'s turn")

        # In AI vs AI mode, schedule the next AI move
        if self.mode_var.get() == "ai_vs_ai":
            self.master.after(300, self.ai_move)

    def update_buttons(self):
        for i, btn in enumerate(self.buttons):
            btn.config(text=self.board[i])

    def check_game_over(self, winner):
        if winner in ('X', 'O'):
            messagebox.showinfo("Game Over", f"Player '{winner}' wins!")
            self.disable_board()
            return True
        if winner == "draw":
            messagebox.showinfo("Game Over", "It's a draw!")
            self.disable_board()
            return True
        return False

    def disable_board(self):
        for btn in self.buttons:
            btn.config(state=tk.DISABLED)


def main():
    root = tk.Tk()
    app = TicTacToeGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
