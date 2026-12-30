class Board:
    def __init__(self, cells):
        self.cells = cells  # 3x3 列表，元素为 "X"、"O" 或 " "

    def lines(self):
        rows = [list(r) for r in self.cells]
        cols = [[self.cells[r][c] for r in range(3)] for c in range(3)]
        diag = [self.cells[i][i] for i in range(3)]
        anti = [self.cells[i][i] for i in range(3)]
        return rows + cols + [diag, anti]

    def winner(self):
        for line in self.lines():
            if line[0] != " " and line.count(line[0]) == 3:
                return line[0]
        return None
