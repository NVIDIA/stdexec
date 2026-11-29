/*
    Copyright (c) 2005-2021 Intel Corporation
    Copyright (c) Facebook, Inc. and its affiliates.
    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at
        http://www.apache.org/licenses/LICENSE-2.0
    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    Copyright 2026 NVIDIA Corp.
*/

// This sudoku code was originally taken from TBB examples/thread_group/sudoku.
// The TBB example leaks: https://github.com/oneapi-src/oneTBB/issues/568. The
// code was modified by Kirk Shoop to use libunifex instead of TBB and to remove
// the leaks. The code was later modified by David Olsen to use stdexec instead
// of libunifex to be a test in the NVHPC test suite for stdexec.

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <format>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

#include <stdexec/execution.hpp>

constexpr size_t BOARD_DIM = 9;

using DoubleSeconds = std::chrono::duration<double>;
using InitValues    = std::array<std::array<unsigned short, BOARD_DIM>, BOARD_DIM>;

constexpr InitValues initValues0 = {
  {{1, 0, 0, 9, 0, 0, 0, 8, 0},
   {0, 8, 0, 2, 0, 0, 0, 0, 0},
   {0, 0, 5, 0, 0, 0, 7, 0, 0},
   {0, 5, 2, 1, 0, 0, 4, 0, 0},
   {0, 0, 0, 0, 0, 5, 0, 0, 7},
   {4, 0, 0, 7, 0, 0, 0, 3, 0},
   {0, 3, 0, 0, 0, 2, 0, 0, 5},
   {0, 0, 0, 0, 0, 0, 1, 0, 0},
   {5, 0, 0, 0, 1, 0, 0, 0, 0}}
};
constexpr InitValues initValues1 = {
  {{2, 0, 1, 0, 0, 0, 0, 8, 0},
   {0, 8, 0, 2, 1, 9, 6, 0, 0},
   {0, 0, 5, 0, 0, 0, 7, 0, 0},
   {0, 5, 2, 1, 0, 0, 4, 0, 0},
   {0, 0, 0, 0, 0, 5, 0, 0, 7},
   {4, 0, 0, 7, 0, 0, 0, 3, 0},
   {0, 3, 0, 0, 0, 2, 0, 0, 5},
   {0, 0, 0, 0, 3, 0, 1, 0, 0},
   {5, 0, 0, 0, 8, 0, 0, 0, 6}}
};
constexpr InitValues initValues2 = {
  {{1, 0, 0, 9, 0, 0, 0, 8, 0},
   {0, 0, 0, 2, 0, 0, 0, 0, 0},
   {0, 0, 5, 0, 0, 0, 7, 0, 0},
   {0, 5, 2, 6, 0, 0, 4, 0, 0},
   {0, 0, 0, 0, 0, 5, 0, 0, 7},
   {4, 0, 0, 7, 0, 0, 0, 3, 0},
   {0, 3, 0, 0, 0, 2, 0, 0, 5},
   {0, 0, 0, 0, 0, 0, 1, 0, 0},
   {5, 0, 0, 0, 1, 0, 0, 0, 0}}
};
constexpr InitValues initValues3 = {
  {{1, 0, 0, 9, 0, 0, 0, 8, 0},
   {0, 0, 0, 2, 0, 0, 0, 0, 0},
   {0, 0, 5, 0, 0, 0, 7, 0, 0},
   {0, 0, 2, 6, 0, 0, 0, 0, 0},
   {0, 0, 0, 0, 0, 5, 0, 0, 7},
   {4, 0, 0, 0, 0, 0, 0, 3, 0},
   {0, 3, 0, 0, 0, 2, 0, 0, 5},
   {0, 0, 0, 0, 0, 0, 1, 0, 0},
   {5, 0, 0, 0, 1, 0, 0, 0, 0}}
};
constexpr std::array<InitValues, 4> allInitValues = {initValues0,
                                                     initValues1,
                                                     initValues2,
                                                     initValues3};

struct BoardElement
{
  unsigned short solvedElement;
  size_t         potentialSet;
};

// A 9x9 board. The board owns its cells and implements the rules that operate on them.
class Board
{
 private:
  std::array<std::array<BoardElement, BOARD_DIM>, BOARD_DIM> cells;

 public:
  [[nodiscard]]
  BoardElement const &getCellAt(size_t row, size_t col) const noexcept
  {
    return cells[row][col];
  }

  void setCellAt(size_t row, size_t col, BoardElement value) noexcept
  {
    cells[row][col] = value;
  }

  explicit Board(InitValues const &values) noexcept
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        setCellAt(row, col, {values[row][col], 0});
      }
    }
  }

  void clear() noexcept
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        setCellAt(row, col, {0, 0});
      }
    }
  }

  void clearPotentials() noexcept
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        BoardElement cell = getCellAt(row, col);
        cell.potentialSet = 0;
        setCellAt(row, col, cell);
      }
    }
  }

  void print() const
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        std::cout << std::format(" {}", getCellAt(row, col).solvedElement);
        if (col == 2 || col == 5)
        {
          std::cout << std::format(" |");
        }
      }
      std::cout << '\n';
      if (row == 2 || row == 5)
      {
        std::cout << std::format(" ---------------------\n");
      }
    }
  }

  void printPotentials() const
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        if (getCellAt(row, col).solvedElement)
        {
          std::cout << std::format(" {:4d} ", getCellAt(row, col).solvedElement);
        }
        else
        {
          std::cout << std::format(" [{:4}]", getCellAt(row, col).potentialSet);
        }
        if (col == 2 || col == 5)
        {
          std::cout << std::format(" |");
        }
      }
      std::cout << '\n';
      if (row == 2 || row == 5)
      {
        std::cout << std::format(" ----------------------------------------------------------------"
                                 "--\n");
      }
    }
  }

  [[nodiscard]]
  bool isFixed() const noexcept
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        if (getCellAt(row, col).solvedElement == 0)
        {
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]]
  bool inRow(size_t row, size_t col, unsigned short value) const noexcept
  {
    for (size_t c = 0; c < BOARD_DIM; ++c)
    {
      if (c != col && getCellAt(row, c).solvedElement == value)
      {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]]
  bool inCol(size_t row, size_t col, unsigned short value) const noexcept
  {
    for (size_t r = 0; r < BOARD_DIM; ++r)
    {
      if (r != row && getCellAt(r, col).solvedElement == value)
      {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]]
  bool inBlock(size_t row, size_t col, unsigned short value) const noexcept
  {
    size_t blockRow = row / 3 * 3;
    size_t blockCol = col / 3 * 3;
    for (size_t i = blockRow; i < blockRow + 3; ++i)
    {
      for (size_t j = blockCol; j < blockCol + 3; ++j)
      {
        if (!(i == row && j == col) && getCellAt(i, j).solvedElement == value)
        {
          return true;
        }
      }
    }
    return false;
  }

  void calculatePotentials() noexcept
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        BoardElement cell = getCellAt(row, col);
        cell.potentialSet = 0;
        if (!cell.solvedElement)
        {
          for (size_t potential = 1; potential <= BOARD_DIM; ++potential)
          {
            if (!inRow(row, col, potential) && !inCol(row, col, potential)
                && !inBlock(row, col, potential))
            {
              cell.potentialSet |= 1 << (potential - 1);
            }
          }
        }
        setCellAt(row, col, cell);
      }
    }
  }

  [[nodiscard]]
  bool isValid() const noexcept
  {
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        BoardElement const &cell = getCellAt(row, col);
        if (cell.solvedElement)
        {
          if (inRow(row, col, cell.solvedElement) || inCol(row, col, cell.solvedElement)
              || inBlock(row, col, cell.solvedElement))
          {
            return false;
          }
        }
      }
    }
    return true;
  }

  [[nodiscard]]
  bool examinePotentials(bool &progress) noexcept
  {
    bool singletons = false;
    for (size_t row = 0; row < BOARD_DIM; ++row)
    {
      for (size_t col = 0; col < BOARD_DIM; ++col)
      {
        BoardElement cell = getCellAt(row, col);
        if (cell.solvedElement == 0 && cell.potentialSet == 0)  // empty set
        {
          return false;
        }
        // Check if potentialSet is a power of 2 (only one bit set)
        if (std::popcount(cell.potentialSet) == 1)
        {
          // It's a singleton - solve it countr_zero gives the bit position
          // (0-indexed), add 1 to get the element value
          cell.solvedElement = std::countr_zero(cell.potentialSet) + 1;
          singletons         = true;
        }
        setCellAt(row, col, cell);
      }
    }
    progress = singletons;
    return isValid();
  }
};

// Configuration for a single solve. Set once per run and only read afterwards.
struct SolveOptions
{
  bool findOne = false;
  bool verbose = false;
};

// Counters for a single solve. Updated concurrently by the solver tasks.
struct SolveStats
{
  std::atomic<size_t> solutions = 0;
  std::atomic<size_t> tasks     = 0;
  std::atomic<size_t> races     = 0;
};

// Everything a solver task needs. The scope, stop source, and stats are owned by
// solve() and must outlive every task spawned for that solve.
struct SolveContext
{
  stdexec::parallel_scheduler     scheduler;
  stdexec::simple_counting_scope &scope;
  stdexec::inplace_stop_source   &stopSource;
  SolveStats                     &stats;
  SolveOptions const             &options;
};

struct SolveResult
{
  size_t                              solutions;
  size_t                              tasks;
  size_t                              races;
  std::chrono::steady_clock::duration elapsed;
};

void spawnPartialSolve(SolveContext           context,
                       std::unique_ptr<Board> board,
                       size_t                 firstPotentialSet);

void partialSolve(SolveContext context, std::unique_ptr<Board> board, size_t firstPotentialSet)
{
  if (context.stopSource.stop_requested())
  {
    ++context.stats.races;
    return;
  }
  if (board->isFixed())
  {
    if (++context.stats.solutions == 1 && context.options.verbose)
    {
      board->print();
    }
    if (context.options.findOne)
    {
      context.stopSource.request_stop();
    }
    return;
  }
  board->calculatePotentials();
  bool progress = true;
  bool success  = board->examinePotentials(progress);
  if (success && progress)
  {
    partialSolve(context, std::move(board), firstPotentialSet);
    return;
  }
  else if (success && !progress)
  {
    size_t row = firstPotentialSet / BOARD_DIM;
    size_t col = firstPotentialSet % BOARD_DIM;
    while (row < BOARD_DIM && board->getCellAt(row, col).solvedElement != 0)
    {
      ++firstPotentialSet;
      row = firstPotentialSet / BOARD_DIM;
      col = firstPotentialSet % BOARD_DIM;
    }
    auto potentialBoard = [context, firstPotentialSet, board = std::move(board)](
                            unsigned short potential) mutable -> void
    {
      size_t row = firstPotentialSet / BOARD_DIM;
      size_t col = firstPotentialSet % BOARD_DIM;
      if (1 << (potential - 1) & board->getCellAt(row, col).potentialSet)
      {
        // The copy also carries potentialSet, which is recalculated before it is read.
        std::unique_ptr<Board> newBoard = std::make_unique<Board>(*board);
        BoardElement           cell     = newBoard->getCellAt(row, col);
        cell.solvedElement              = potential;
        newBoard->setCellAt(row, col, cell);
        spawnPartialSolve(context, std::move(newBoard), firstPotentialSet);
      }
    };
    for (int i = 1; i < 10; ++i)
    {
      potentialBoard(i);
    }
  }
}

void spawnPartialSolve(SolveContext context, std::unique_ptr<Board> board, size_t firstPotentialSet)
{
  stdexec::spawn(stdexec::schedule(context.scheduler)
                   | stdexec::then(
                     [context, firstPotentialSet, board = std::move(board)]() mutable -> void
                     {
                       ++context.stats.tasks;
                       partialSolve(context, std::move(board), firstPotentialSet);
                     })
                   | stdexec::upon_error(
                     [](auto) noexcept -> void { }),  // no-op, just swallow errors
                 context.scope.get_token());
}

[[nodiscard]]
SolveResult solve(stdexec::parallel_scheduler scheduler,
                  InitValues const           &initValues,
                  SolveOptions const         &options)
{
  SolveStats                   stats;
  std::unique_ptr<Board>       startBoard = std::make_unique<Board>(initValues);
  auto                         start      = std::chrono::steady_clock::now();
  stdexec::inplace_stop_source stopSource;
  auto                         canceled = [&options]() -> void
  {
    if (options.verbose)
    {
      std::cout << std::format("\ncanceled \n\n");
    }
  };
  stdexec::inplace_stop_token::template callback_type<decltype(canceled)> callback(
    stopSource.get_token(),
    canceled);
  stdexec::simple_counting_scope scope;
  SolveContext                   context = {
    .scheduler  = scheduler,
    .scope      = scope,
    .stopSource = stopSource,
    .stats      = stats,
    .options    = options,
  };
  spawnPartialSolve(context, std::move(startBoard), 0);
  stdexec::sync_wait(scope.join());
  return SolveResult{.solutions = stats.solutions.load(),
                     .tasks     = stats.tasks.load(),
                     .races     = stats.races.load(),
                     .elapsed   = std::chrono::steady_clock::now() - start};
}

int main(int argc, char *argv[])
{
  bool         silent = false;
  SolveOptions options;

  std::vector<std::string_view> args(argv + 1, argv + argc);
  for (std::string_view arg: args)
  {
    if (arg == "find-one")
    {
      options.findOne = true;
    }
    else if (arg == "verbose")
    {
      options.verbose = true;
    }
    else if (arg == "silent")
    {
      silent = true;
    }
    else
    {
      std::cout << std::format("unrecognized argument: -> {}", arg);
    }
  }

  if (silent)
  {
    options.verbose = false;
  }

  auto oneSolve = [&](InitValues const &initValues, SolveOptions const &runOptions) -> void
  {
    SolveResult result = solve(stdexec::get_parallel_scheduler(), initValues, runOptions);
    if (!silent)
    {
      if (runOptions.findOne)
      {
        std::cout << std::format("Sudoku: Time for first solution using {:5} tasks with {:5} "
                                 "races: {:9.6f}s\n",
                                 result.tasks,
                                 result.races,
                                 std::chrono::duration_cast<DoubleSeconds>(result.elapsed).count());
      }
      else
      {
        std::cout << std::format("Sudoku: Time for all {:6} solutions using {:7} tasks: {:9.6f}s\n",
                                 result.solutions,
                                 result.tasks,
                                 std::chrono::duration_cast<DoubleSeconds>(result.elapsed).count());
      }
    }
  };

  for (InitValues const &initValues: allInitValues)
  {
    SolveOptions allSolutions = options;
    allSolutions.findOne      = false;
    oneSolve(initValues, allSolutions);

    SolveOptions firstSolution = options;
    firstSolution.findOne      = true;
    oneSolve(initValues, firstSolution);
  }
}
