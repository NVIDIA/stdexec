/*
 * Copyright (c) 2022 NVIDIA Corporation
 *
 * Licensed under the Apache License Version 2.0 with LLVM Exceptions
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *   https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>

#include <cuda/std/tuple>

#include <cstddef>
#include <new>

#include "common.cuh"
#include "nvexec/detail/variant.cuh"

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_EDG(cuda_compile)

using nvexec::variant_t;
using nvexec::visit;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_variant_test
{
  int variant_destructor_calls = 0;

  struct variant_destructor_probe
  {
    STDEXEC_ATTRIBUTE(host, device)
    variant_destructor_probe() = default;

    STDEXEC_ATTRIBUTE(host, device)
    ~variant_destructor_probe()
    {
      NV_IF_TARGET(NV_IS_HOST, (++variant_destructor_calls;));
    }
  };

  TEST_CASE("nvexec variant max size is correct", "[cuda][stream][containers][variant]")
  {
    STATIC_REQUIRE(variant_t<double>::max_size == sizeof(double));
    STATIC_REQUIRE(variant_t<int, double>::max_size == sizeof(double));
    STATIC_REQUIRE(variant_t<char, int, double>::max_size == sizeof(double));
    STATIC_REQUIRE(variant_t<char, int>::max_size == sizeof(int));
    STATIC_REQUIRE(variant_t<char>::max_size == sizeof(char));
  }

  TEST_CASE("nvexec variant max alignment is correct", "[cuda][stream][containers][variant]")
  {
    STATIC_REQUIRE(variant_t<double>::max_size == std::alignment_of_v<double>);
    STATIC_REQUIRE(variant_t<int, double>::max_size == std::alignment_of_v<double>);
    STATIC_REQUIRE(variant_t<char, int, double>::max_size == std::alignment_of_v<double>);
    STATIC_REQUIRE(variant_t<char, int>::max_size == std::alignment_of_v<int>);
    STATIC_REQUIRE(variant_t<char>::max_size == std::alignment_of_v<char>);
  }

  TEST_CASE("nvexec variant size is correct", "[cuda][stream][containers][variant]")
  {
    STATIC_REQUIRE(variant_t<double>::size == 1);
    STATIC_REQUIRE(variant_t<int, double>::size == 2);
    STATIC_REQUIRE(variant_t<char, int, double>::size == 3);
  }

  TEST_CASE("nvexec variant initializes its index before constructing the first alternative",
            "[cuda][stream][containers][variant]")
  {
    using variant_type = variant_t<variant_destructor_probe>;

    alignas(variant_type) std::byte storage[sizeof(variant_type)]{};
    variant_destructor_calls = 0;

    auto* variant = ::new (storage) variant_type;
    CHECK(variant_destructor_calls == 0);

    variant->~variant_type();
    CHECK(variant_destructor_calls == 1);
  }

  TEST_CASE("nvexec variant emplaces alternative from CPU", "[cuda][stream][containers][variant]")
  {
    variant_t<int, double> v;
    REQUIRE(v.index_ == 0);

    v.emplace<double>(4.2);
    visit([](auto alt) { REQUIRE(alt == 4.2); }, v);

    v.emplace<double>(42);
    visit([](auto alt) { REQUIRE(alt == 42); }, v);
  }

  template <class T, class V>
  __global__ void _variant_emplace_kernel(V* v, T alt)
  {
    v->template emplace<T>(alt);
  }

  TEST_CASE("nvexec variant emplaces alternative from GPU", "[cuda][stream][containers][variant]")
  {
    using variant_t = variant_t<int, double>;
    // Note: avoid thrust::universal_vector here. Its default-construction kernel has
    // `&cudaFree` as a template argument, which clang-cuda mangles differently in the
    // host and device compilation passes, so the kernel cannot be found at runtime
    // (cudaErrorSymbolNotFound).
    variant_t* v = nullptr;
    STDEXEC_TRY_CUDA_API(cudaMallocManaged(reinterpret_cast<void**>(&v), sizeof(variant_t)));
    ::new (static_cast<void*>(v)) variant_t();

    REQUIRE(v->index_ == 0);

    _variant_emplace_kernel<<<1, 1>>>(v, 4.2);
    STDEXEC_TRY_CUDA_API(cudaDeviceSynchronize());

    visit([](auto alt) { REQUIRE(alt == 4.2); }, *v);

    _variant_emplace_kernel<<<1, 1>>>(v, 42);
    STDEXEC_TRY_CUDA_API(cudaDeviceSynchronize());

    visit([](auto alt) { REQUIRE(alt == 42); }, *v);

    v->~variant_t();
    STDEXEC_TRY_CUDA_API(cudaFree(v));
  }

  TEST_CASE("nvexec variant works with cuda tuple", "[cuda][stream][containers][variant]")
  {
    variant_t<cuda::std::tuple<int, double>, cuda::std::tuple<char, int>> v;
    REQUIRE(v.index_ == 0);

    v.emplace<cuda::std::tuple<int, double>>(42, 4.2);
    visit(
      [](auto& tuple)
      {
        cuda::std::apply(
          [](auto i, auto d)
          {
            REQUIRE(i == 42);
            REQUIRE(d == 4.2);
          },
          tuple);
      },
      v);

    v.emplace<cuda::std::tuple<char, int>>('f', 4);
    visit(
      [](auto& tuple)
      {
        cuda::std::apply(
          [](auto c, auto i)
          {
            REQUIRE(c == 'f');
            REQUIRE(i == 4);
          },
          tuple);
      },
      v);
  }

  TEST_CASE("nvexec variant internal index bypass works", "[cuda][stream][containers][variant]")
  {
    variant_t<cuda::std::tuple<int, double>, cuda::std::tuple<char, int>> v;

    v.emplace<cuda::std::tuple<int, double>>(42, 4.2);
    visit(
      [](auto& tuple)
      {
        cuda::std::apply(
          [](auto i, auto d)
          {
            REQUIRE(i == 42);
            REQUIRE(d == 4.2);
          },
          tuple);
      },
      v,
      0);

    v.emplace<cuda::std::tuple<char, int>>('f', 4);
    visit(
      [](auto& tuple)
      {
        cuda::std::apply(
          [](auto c, auto i)
          {
            REQUIRE(c == 'f');
            REQUIRE(i == 4);
          },
          tuple);
      },
      v,
      1);
  }
}  // namespace nvexec_variant_test

STDEXEC_PRAGMA_POP()
