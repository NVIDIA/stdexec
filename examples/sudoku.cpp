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
#include <iomanip>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

#include <stdexec/execution.hpp>

constexpr size_t board_dim = 9;

using double_seconds_t = std::chrono::duration<double>;
using init_values_t    = std::array<std::array<unsigned short, board_dim>, board_dim>;

namespace
{
  constexpr init_values_t init_values_0 = {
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
  constexpr init_values_t init_values_1 = {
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
  constexpr init_values_t init_values_2 = {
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
  constexpr init_values_t init_values_3 = {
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
  constexpr std::array<init_values_t, 4> all_init_values = {init_values_0,
                                                            init_values_1,
                                                            init_values_2,
                                                            init_values_3};
}  // namespace

// A 9x9 board. The board owns its cells and implements the rules that operate on them.
class board
{
 public:
  struct element
  {
    unsigned short solved_element;
    size_t         potential_set;
  };

 private:
  std::array<std::array<element, board_dim>, board_dim> cells;

 public:
  [[nodiscard]]
  element const &get_cell_at(size_t row, size_t col) const noexcept
  {
    return cells[row][col];
  }

  void set_cell_at(size_t row, size_t col, element value) noexcept
  {
    cells[row][col] = value;
  }

  explicit board(init_values_t const &values) noexcept
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        set_cell_at(row, col, element{.solved_element = values[row][col], .potential_set = 0});
      }
    }
  }

  void clear() noexcept
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        set_cell_at(row, col, element{.solved_element = 0, .potential_set = 0});
      }
    }
  }

  void clear_potentials() noexcept
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        element cell       = get_cell_at(row, col);
        cell.potential_set = 0;
        set_cell_at(row, col, cell);
      }
    }
  }

  void print() const
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        std::cout << ' ' << get_cell_at(row, col).solved_element;
        if (col == 2 || col == 5)
        {
          std::cout << " |";
        }
      }
      std::cout << '\n';
      if (row == 2 || row == 5)
      {
        std::cout << " ---------------------\n";
      }
    }
  }

  void print_potentials() const
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        if (get_cell_at(row, col).solved_element != 0)
        {
          std::cout << ' ' << std::setw(4) << get_cell_at(row, col).solved_element << ' ';
        }
        else
        {
          std::cout << " [" << std::setw(4) << get_cell_at(row, col).potential_set << ']';
        }
        if (col == 2 || col == 5)
        {
          std::cout << " |";
        }
      }
      std::cout << '\n';
      if (row == 2 || row == 5)
      {
        std::cout << " ----------------------------------------------------------------"
                     "--\n";
      }
    }
  }

  [[nodiscard]]
  bool is_fixed() const noexcept
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        if (get_cell_at(row, col).solved_element == 0)
        {
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]]
  bool in_row(size_t row, size_t col, unsigned short value) const noexcept
  {
    for (size_t c = 0; c < board_dim; ++c)
    {
      if (c != col && get_cell_at(row, c).solved_element == value)
      {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]]
  bool in_column(size_t row, size_t col, unsigned short value) const noexcept
  {
    for (size_t r = 0; r < board_dim; ++r)
    {
      if (r != row && get_cell_at(r, col).solved_element == value)
      {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]]
  bool in_block(size_t row, size_t col, unsigned short value) const noexcept
  {
    size_t block_row = row / 3 * 3;
    size_t block_col = col / 3 * 3;
    for (size_t i = block_row; i < block_row + 3; ++i)
    {
      for (size_t j = block_col; j < block_col + 3; ++j)
      {
        if (!(i == row && j == col) && get_cell_at(i, j).solved_element == value)
        {
          return true;
        }
      }
    }
    return false;
  }

  void calculate_potentials() noexcept
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        element cell       = get_cell_at(row, col);
        cell.potential_set = 0;
        if (cell.solved_element == 0)
        {
          for (size_t potential = 1; potential <= board_dim; ++potential)
          {
            if (!in_row(row, col, potential) && !in_column(row, col, potential)
                && !in_block(row, col, potential))
            {
              cell.potential_set |= 1 << (potential - 1);
            }
          }
        }
        set_cell_at(row, col, cell);
      }
    }
  }

  [[nodiscard]]
  bool is_valid() const noexcept
  {
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        element const &cell = get_cell_at(row, col);
        if (cell.solved_element != 0)
        {
          if (in_row(row, col, cell.solved_element) || in_column(row, col, cell.solved_element)
              || in_block(row, col, cell.solved_element))
          {
            return false;
          }
        }
      }
    }
    return true;
  }

  [[nodiscard]]
  bool examine_potentials(bool &progress) noexcept
  {
    bool singletons = false;
    for (size_t row = 0; row < board_dim; ++row)
    {
      for (size_t col = 0; col < board_dim; ++col)
      {
        element cell = get_cell_at(row, col);
        if (cell.solved_element == 0 && cell.potential_set == 0)  // empty set
        {
          return false;
        }
        // Check if potential_set is a power of 2 (only one bit set)
        if (std::popcount(cell.potential_set) == 1)
        {
          // It's a singleton - solve it countr_zero gives the bit position
          // (0-indexed), add 1 to get the element value
          cell.solved_element = std::countr_zero(cell.potential_set) + 1;
          singletons          = true;
        }
        set_cell_at(row, col, cell);
      }
    }
    progress = singletons;
    return is_valid();
  }
};

// Configuration for a single solve. Set once per run and only read afterwards.
struct solve_options
{
  bool find_one = false;
  bool verbose  = false;
};

// Counters for a single solve. Updated concurrently by the solver tasks.
struct solve_stats
{
  std::atomic<size_t> solutions = 0;
  std::atomic<size_t> tasks     = 0;
  std::atomic<size_t> races     = 0;
};

// Everything a solver task needs. The scope, stop source, and stats are owned by
// solve() and must outlive every task spawned for that solve.
struct solve_context
{
  stdexec::parallel_scheduler     scheduler;
  stdexec::simple_counting_scope &scope;
  stdexec::inplace_stop_source   &stop_source;
  solve_stats                    &stats;
  solve_options const            &options;
};

struct solve_result
{
  size_t                              solutions;
  size_t                              tasks;
  size_t                              races;
  std::chrono::steady_clock::duration elapsed;
};

void spawn_partial_solve(solve_context          context,
                         std::unique_ptr<board> board_to_solve,
                         size_t                 first_potential_set);

void partial_solve(solve_context          context,
                   std::unique_ptr<board> board_to_solve,
                   size_t                 first_potential_set)
{
  if (context.stop_source.stop_requested())
  {
    ++context.stats.races;
    return;
  }
  if (board_to_solve->is_fixed())
  {
    if (++context.stats.solutions == 1 && context.options.verbose)
    {
      board_to_solve->print();
    }
    if (context.options.find_one)
    {
      context.stop_source.request_stop();
    }
    return;
  }
  board_to_solve->calculate_potentials();
  bool progress = true;
  bool success  = board_to_solve->examine_potentials(progress);
  if (success && progress)
  {
    partial_solve(context, std::move(board_to_solve), first_potential_set);
    return;
  }
  else if (success && !progress)
  {
    size_t row = first_potential_set / board_dim;
    size_t col = first_potential_set % board_dim;
    while (row < board_dim && board_to_solve->get_cell_at(row, col).solved_element != 0)
    {
      ++first_potential_set;
      row = first_potential_set / board_dim;
      col = first_potential_set % board_dim;
    }
    auto potential_board =
      [context, first_potential_set, board_to_solve = std::move(board_to_solve)](
        unsigned short potential) mutable -> void
    {
      size_t row = first_potential_set / board_dim;
      size_t col = first_potential_set % board_dim;
      if (1 << (potential - 1) & board_to_solve->get_cell_at(row, col).potential_set)
      {
        // The copy also carries potential_set, which is recalculated before it is read.
        std::unique_ptr<board> new_board = std::make_unique<board>(*board_to_solve);
        board::element         cell      = new_board->get_cell_at(row, col);
        cell.solved_element              = potential;
        new_board->set_cell_at(row, col, cell);
        spawn_partial_solve(context, std::move(new_board), first_potential_set);
      }
    };
    for (int i = 1; i < 10; ++i)
    {
      potential_board(i);
    }
  }
}

void spawn_partial_solve(solve_context          context,
                         std::unique_ptr<board> board_to_solve,
                         size_t                 first_potential_set)
{
  stdexec::spawn(
    stdexec::schedule(context.scheduler)
      | stdexec::then(
        [context, first_potential_set, board_to_solve = std::move(board_to_solve)]() mutable -> void
        {
          ++context.stats.tasks;
          partial_solve(context, std::move(board_to_solve), first_potential_set);
        })
      | stdexec::upon_error([](auto) noexcept -> void {}),  // no-op, just swallow errors
    context.scope.get_token());
}

[[nodiscard]]
solve_result solve(stdexec::parallel_scheduler scheduler,
                   init_values_t const        &init_values,
                   solve_options const        &options)
{
  solve_stats                  stats;
  std::unique_ptr<board>       start_board = std::make_unique<board>(init_values);
  auto                         start       = std::chrono::steady_clock::now();
  stdexec::inplace_stop_source stop_source;
  auto                         cancelled = [&options]() -> void
  {
    if (options.verbose)
    {
      std::cout << "\nCancelled \n\n";
    }
  };
  stdexec::inplace_stop_token::template callback_type<decltype(cancelled)> callback(
    stop_source.get_token(),
    cancelled);
  stdexec::simple_counting_scope scope;
  solve_context                  context = {
                     .scheduler   = scheduler,
                     .scope       = scope,
                     .stop_source = stop_source,
                     .stats       = stats,
                     .options     = options,
  };
  spawn_partial_solve(context, std::move(start_board), 0);
  stdexec::sync_wait(scope.join());
  return solve_result{.solutions = stats.solutions.load(),
                      .tasks     = stats.tasks.load(),
                      .races     = stats.races.load(),
                      .elapsed   = std::chrono::steady_clock::now() - start};
}

int main(int argc, char *argv[])
{
  bool          silent = false;
  solve_options options;

  std::vector<std::string_view> args(argv + 1, argv + argc);
  for (std::string_view arg: args)
  {
    if (arg == "find-one")
    {
      options.find_one = true;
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
      std::cout << "Unrecognized argument: -> " << arg;
    }
  }

  if (silent)
  {
    options.verbose = false;
  }

  auto one_solve = [&](init_values_t const &init_values, solve_options const &run_options) -> void
  {
    solve_result result = solve(stdexec::get_parallel_scheduler(), init_values, run_options);
    if (!silent)
    {
      if (run_options.find_one)
      {
        std::cout << "Sudoku: Time for first solution using " << std::setw(5) << result.tasks
                  << " tasks with " << std::setw(5) << result.races << " races: " << std::fixed
                  << std::setprecision(6) << std::setw(9)
                  << std::chrono::duration_cast<double_seconds_t>(result.elapsed).count() << "s\n";
      }
      else
      {
        std::cout << "Sudoku: Time for all " << std::setw(6) << result.solutions
                  << " solutions using " << std::setw(7) << result.tasks << " tasks: " << std::fixed
                  << std::setprecision(6) << std::setw(9)
                  << std::chrono::duration_cast<double_seconds_t>(result.elapsed).count() << "s\n";
      }
    }
  };

  for (init_values_t const &init_values: all_init_values)
  {
    solve_options all_solutions = options;
    all_solutions.find_one      = false;
    one_solve(init_values, all_solutions);

    solve_options first_solution = options;
    first_solution.find_one      = true;
    one_solve(init_values, first_solution);
  }
}
