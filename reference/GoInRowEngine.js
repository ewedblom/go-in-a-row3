const GameEngine = require('./GameEngine');

/**
 * Go-in-Row game engine implementation
 * Combines Go mechanics (capture, Ko rule, suicide prevention) with Connect-5 win condition
 */
class GoInRowEngine extends GameEngine {
  constructor(config = {}) {
    super({
      boardSize: 13,
      winLength: 5,
      ...config
    });
    this.type = 'go-in-row';
  }

  /**
   * Initialize a new Go-in-Row game
   * @param {Array} players - Array of player objects
   * @returns {Object} Initial game state
   */
  initializeGame(players) {
    if (players.length !== 2) {
      throw new Error('Go-in-Row requires exactly 2 players');
    }

    const boardSize = this.config.boardSize || 13;
    const board = [];
    for (let i = 0; i < boardSize; i++) {
      board.push(new Array(boardSize).fill(null));
    }

    return {
      type: this.type,
      board: board,
      players: players.map((player, index) => ({
        ...player,
        playerNumber: index + 1 // Player 1 or 2
      })),
      currentTurn: players[0].userId,
      status: 'playing',
      winner: null,
      winningLine: null,
      capturedPieces: { 1: 0, 2: 0 },
      koPoint: null,
      lastMove: null,
      startedAt: new Date().toISOString()
    };
  }

  /**
   * Process a move in the Go-in-Row game
   * @param {Object} gameState - Current game state
   * @param {Object} move - Move to process ({ row, col })
   * @param {string} playerId - ID of player making the move
   * @returns {Object} Result object with updated game state or error
   */
  processMove(gameState, move, playerId) {
    // Validate game status
    if (gameState.status !== 'playing') {
      return { error: 'Game is not active' };
    }

    // Validate turn
    if (gameState.currentTurn !== playerId) {
      return { error: 'Not your turn' };
    }

    // Validate move shape before destructuring
    if (!move || !Number.isInteger(move.row) || !Number.isInteger(move.col)) {
      return { error: 'Invalid move' };
    }

    // Validate move
    if (!this.isValidMove(gameState, move, playerId)) {
      return { error: 'Invalid move' };
    }

    // Find player
    const player = gameState.players.find(p => p.userId === playerId);
    if (!player) {
      return { error: 'Player not found' };
    }

    const playerNumber = player.playerNumber;
    const { row, col } = move;

    // Clone game state to avoid mutations
    const updatedState = JSON.parse(JSON.stringify(gameState));

    // Place piece and handle captures
    try {
      const captured = this._placePiece(updatedState, row, col, playerNumber);
      
      // Update captured pieces count
      if (captured.length > 0) {
        updatedState.capturedPieces[playerNumber] += captured.length;
      }

      // Set lastMove before checking win (needed for win check)
      updatedState.lastMove = { row, col };

      // Check for win FIRST - if the move wins, allow it even if it's suicide
      const winResult = this.checkGameOver(updatedState);
      if (winResult.winner) {
        updatedState.status = 'finished';
        updatedState.winner = playerId;
        updatedState.winningLine = winResult.line;
      } else {
        // Only check for suicide if the move doesn't win
        // Check for suicide (only if no captures)
        if (captured.length === 0 && this._wouldBeSuicide(updatedState, row, col, playerNumber)) {
          return { error: 'Suicide move not allowed (doesn\'t capture any pieces)' };
        }

        // Switch turns, or end in a draw if the next player has no legal move
        const nextTurnId = this.getNextTurn(updatedState, playerId);
        if (this._hasAnyLegalMove(updatedState, nextTurnId)) {
          updatedState.currentTurn = nextTurnId;
        } else {
          updatedState.status = 'finished';
          updatedState.winner = 'draw';
        }
      }

      return { success: true, gameState: updatedState };
    } catch (error) {
      return { error: error.message };
    }
  }

  /**
   * Check if the game is over (win condition)
   * @param {Object} gameState - Current game state
   * @returns {Object} Result with winner and winning line if game is over
   */
  checkGameOver(gameState) {
    if (!gameState.lastMove) {
      return { winner: null, line: null };
    }

    const { row, col } = gameState.lastMove;
    const player = gameState.board[row][col];
    
    if (player === null) {
      return { winner: null, line: null };
    }

    const winLength = this.config.winLength || 5;
    const boardSize = this.config.boardSize || 13;

    // Check four directions
    const directions = [
      [0, 1],   // horizontal
      [1, 0],   // vertical
      [1, 1],   // diagonal \
      [1, -1]   // anti-diagonal /
    ];

    for (const [dr, dc] of directions) {
      const line = this._countLine(gameState.board, row, col, dr, dc, player, boardSize);
      if (line.length >= winLength) {
        return { winner: player, line: line };
      }
    }

    return { winner: null, line: null };
  }

  /**
   * Count consecutive pieces in a line
   * @param {Array} board - 2D board array
   * @param {number} row - Starting row
   * @param {number} col - Starting column
   * @param {number} dr - Row direction
   * @param {number} dc - Column direction
   * @param {number} player - Player number
   * @param {number} boardSize - Board size
   * @returns {Array} Array of [row, col] positions in the line
   */
  _countLine(board, row, col, dr, dc, player, boardSize) {
    const line = [[row, col]];

    // Check in positive direction
    let r = row + dr;
    let c = col + dc;
    while (r >= 0 && r < boardSize && c >= 0 && c < boardSize && board[r][c] === player) {
      line.push([r, c]);
      r += dr;
      c += dc;
    }

    // Check in negative direction
    r = row - dr;
    c = col - dc;
    while (r >= 0 && r < boardSize && c >= 0 && c < boardSize && board[r][c] === player) {
      line.unshift([r, c]);
      r -= dr;
      c -= dc;
    }

    return line;
  }

  /**
   * Get valid moves for a player
   * @param {Object} gameState - Current game state
   * @param {string} playerId - ID of player
   * @returns {Array} Array of valid moves
   */
  getValidMoves(gameState, playerId) {
    if (gameState.currentTurn !== playerId || gameState.status !== 'playing') {
      return [];
    }

    const boardSize = this.config.boardSize || 13;
    const validMoves = [];

    for (let row = 0; row < boardSize; row++) {
      for (let col = 0; col < boardSize; col++) {
        if (this.isValidMove(gameState, { row, col }, playerId)) {
          validMoves.push({ row, col });
        }
      }
    }

    return validMoves;
  }

  /**
   * Validate if a move is legal
   * @param {Object} gameState - Current game state
   * @param {Object} move - Move to validate ({ row, col })
   * @param {string} playerId - ID of player making the move
   * @returns {boolean} True if move is valid, false otherwise
   */
  isValidMove(gameState, move, playerId) {
    // Reject malformed moves before destructuring
    if (!move || !Number.isInteger(move.row) || !Number.isInteger(move.col)) {
      return false;
    }

    const { row, col } = move;
    const boardSize = this.config.boardSize || 13;

    // Check if position is within bounds
    if (row < 0 || row >= boardSize || col < 0 || col >= boardSize) {
      return false;
    }

    // Check if cell is empty
    if (gameState.board[row][col] !== null) {
      return false;
    }

    // Check if it's the player's turn
    if (gameState.currentTurn !== playerId) {
      return false;
    }

    // Check Ko rule
    if (gameState.koPoint && gameState.koPoint.row === row && gameState.koPoint.col === col) {
      return false;
    }

    return true;
  }

  /**
   * Get the next player's turn
   * @param {Object} gameState - Current game state
   * @param {string} currentPlayerId - ID of current player
   * @returns {string} ID of next player
   */
  getNextTurn(gameState, currentPlayerId) {
    const nextPlayer = gameState.players.find(p => p.userId !== currentPlayerId);
    return nextPlayer ? nextPlayer.userId : currentPlayerId;
  }

  // ========== Board Logic Methods ==========

  /**
   * Place a piece on the board and handle captures
   * @param {Object} gameState - Game state (will be modified)
   * @param {number} row - Row index
   * @param {number} col - Column index
   * @param {number} playerNumber - Player number (1 or 2)
   * @returns {Array} Array of [row, col] positions that were captured
   */
  _placePiece(gameState, row, col, playerNumber) {
    const boardSize = this.config.boardSize || 13;

    // Validate position
    if (row < 0 || row >= boardSize || col < 0 || col >= boardSize) {
      throw new Error(`Position (${row}, ${col}) is outside board bounds`);
    }

    if (gameState.board[row][col] !== null) {
      throw new Error(`Position (${row}, ${col}) is already occupied`);
    }

    // Check Ko rule
    if (gameState.koPoint && gameState.koPoint.row === row && gameState.koPoint.col === col) {
      throw new Error(`Position (${row}, ${col}) violates Ko rule (cannot immediately recapture)`);
    }

    // Place the piece
    gameState.board[row][col] = playerNumber;

    // Check for captures
    const captured = this._checkCaptures(gameState, row, col, playerNumber);

    // Remove captured pieces
    for (const [r, c] of captured) {
      gameState.board[r][c] = null;
    }

    // Update Ko point: if exactly one stone was captured, that position is forbidden next turn
    if (captured.length === 1) {
      gameState.koPoint = { row: captured[0][0], col: captured[0][1] };
    } else {
      gameState.koPoint = null;
    }

    return captured;
  }

  /**
   * Get orthogonal neighbors of a position
   * @param {number} row - Row index
   * @param {number} col - Column index
   * @param {number} boardSize - Board size
   * @returns {Array} Array of [row, col] neighbor positions
   */
  _getNeighbors(row, col, boardSize) {
    const neighbors = [];
    const directions = [[-1, 0], [1, 0], [0, -1], [0, 1]]; // up, down, left, right

    for (const [dr, dc] of directions) {
      const r = row + dr;
      const c = col + dc;
      if (r >= 0 && r < boardSize && c >= 0 && c < boardSize) {
        neighbors.push([r, c]);
      }
    }

    return neighbors;
  }

  /**
   * Find all connected pieces of the same player using BFS
   * @param {Array} board - 2D board array
   * @param {number} row - Starting row
   * @param {number} col - Starting column
   * @param {number} boardSize - Board size
   * @returns {Set} Set of [row, col] positions in the group (as strings for Set comparison)
   */
  _findGroup(board, row, col, boardSize) {
    const player = board[row][col];
    if (player === null) {
      return new Set();
    }

    const group = new Set();
    const queue = [[row, col]];
    const visited = new Set();
    const key = (r, c) => `${r},${c}`;

    while (queue.length > 0) {
      const [r, c] = queue.shift();
      const k = key(r, c);

      if (visited.has(k)) {
        continue;
      }

      visited.add(k);

      if (board[r][c] === player) {
        group.add(key(r, c));

        // Add neighbors to queue
        const neighbors = this._getNeighbors(r, c, boardSize);
        for (const [nr, nc] of neighbors) {
          const nk = key(nr, nc);
          if (!visited.has(nk)) {
            queue.push([nr, nc]);
          }
        }
      }
    }

    return group;
  }

  /**
   * Count liberties (empty adjacent cells) of a group
   * @param {Array} board - 2D board array
   * @param {Set} group - Set of group positions (as strings)
   * @param {number} boardSize - Board size
   * @returns {number} Number of unique empty cells adjacent to the group
   */
  _countLiberties(board, group, boardSize) {
    const liberties = new Set();

    for (const posKey of group) {
      const [row, col] = posKey.split(',').map(Number);
      const neighbors = this._getNeighbors(row, col, boardSize);
      for (const [nr, nc] of neighbors) {
        if (board[nr][nc] === null) {
          liberties.add(`${nr},${nc}`);
        }
      }
    }

    return liberties.size;
  }

  /**
   * Check for and identify captured groups after placing a piece
   * @param {Object} gameState - Game state
   * @param {number} row - Row where piece was placed
   * @param {number} col - Column where piece was placed
   * @param {number} playerNumber - Player who placed the piece
   * @returns {Array} Array of [row, col] positions that were captured
   */
  _checkCaptures(gameState, row, col, playerNumber) {
    const boardSize = this.config.boardSize || 13;
    const opponent = 3 - playerNumber; // if player=1, opponent=2; if player=2, opponent=1
    const capturedPositions = [];
    const checkedGroups = new Set();

    // Check all neighbors
    const neighbors = this._getNeighbors(row, col, boardSize);
    for (const [nr, nc] of neighbors) {
      // If neighbor is an opponent piece
      if (gameState.board[nr][nc] === opponent) {
        // Find the group this neighbor belongs to
        const group = this._findGroup(gameState.board, nr, nc, boardSize);
        const groupKey = Array.from(group).sort().join(';');

        // Only check each unique group once
        if (!checkedGroups.has(groupKey)) {
          checkedGroups.add(groupKey);

          // If group has no liberties, it's captured
          if (this._countLiberties(gameState.board, group, boardSize) === 0) {
            // Convert group positions back to [row, col] arrays
            for (const posKey of group) {
              const [r, c] = posKey.split(',').map(Number);
              capturedPositions.push([r, c]);
            }
          }
        }
      }
    }

    return capturedPositions;
  }

  /**
   * Check if placing a piece would result in suicide
   * @param {Object} gameState - Game state (with piece already placed)
   * @param {number} row - Row where piece was placed
   * @param {number} col - Column where piece was placed
   * @param {number} playerNumber - Player who placed the piece
   * @returns {boolean} True if the move would be suicide
   */
  _wouldBeSuicide(gameState, row, col, playerNumber) {
    const boardSize = this.config.boardSize || 13;

    // Find the group containing the placed piece
    const group = this._findGroup(gameState.board, row, col, boardSize);

    // Count liberties of this group
    const liberties = this._countLiberties(gameState.board, group, boardSize);

    // If the group has no liberties, it's suicide
    return liberties === 0;
  }

  /**
   * Check whether a player has at least one legal (non-suicide) move available
   * @param {Object} gameState - Current game state
   * @param {string} playerId - ID of player to check
   * @returns {boolean} True if the player has a legal move
   */
  _hasAnyLegalMove(gameState, playerId) {
    const boardSize = this.config.boardSize || 13;
    const player = gameState.players.find(p => p.userId === playerId);
    if (!player) {
      return false;
    }

    for (let row = 0; row < boardSize; row++) {
      for (let col = 0; col < boardSize; col++) {
        if (gameState.board[row][col] !== null) {
          continue;
        }
        if (gameState.koPoint && gameState.koPoint.row === row && gameState.koPoint.col === col) {
          continue;
        }

        // A placement with an empty neighbor always has a liberty, so it can never be suicide
        const neighbors = this._getNeighbors(row, col, boardSize);
        if (neighbors.some(([r, c]) => gameState.board[r][c] === null)) {
          return true;
        }

        // Otherwise simulate the placement to see if it wins (suicide-win exception), captures, or survives
        const simState = JSON.parse(JSON.stringify(gameState));
        try {
          const captured = this._placePiece(simState, row, col, player.playerNumber);
          simState.lastMove = { row, col };
          if (this.checkGameOver(simState).winner) {
            return true;
          }
          if (captured.length > 0 || !this._wouldBeSuicide(simState, row, col, player.playerNumber)) {
            return true;
          }
        } catch (error) {
          // Treat placement errors as an illegal move and keep searching
        }
      }
    }

    return false;
  }
}

module.exports = GoInRowEngine;
