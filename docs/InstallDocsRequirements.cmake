# =============================================================================
# Copyright 2026 NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

# stdexec_install_docs_requirements(<venv-dir> <requirements-file>)
#
# Creates a Python virtual environment in <venv-dir> and installs the packages
# listed in <requirements-file> into it. The work is skipped if the environment
# already exists and the requirements file has not changed since the last
# install. Uses `uv` if it is on the PATH, and `python -m venv` plus `pip`
# otherwise.
#
# Sets SPHINX_EXECUTABLE (in the calling scope's cache) to the environment's
# sphinx-build.
function(stdexec_install_docs_requirements venv requirements)
  if(WIN32)
    set(venv_bin "${venv}/Scripts")
  else()
    set(venv_bin "${venv}/bin")
  endif()
  set(venv_python "${venv_bin}/python${CMAKE_EXECUTABLE_SUFFIX}")
  set(venv_sphinx "${venv_bin}/sphinx-build${CMAKE_EXECUTABLE_SUFFIX}")
  set(stamp "${venv}/.requirements-sha256")

  file(SHA256 "${requirements}" requirements_hash)
  set(stamped "")
  if(EXISTS "${stamp}")
    file(READ "${stamp}" stamped)
    string(STRIP "${stamped}" stamped)
  endif()

  if(NOT stamped STREQUAL requirements_hash OR NOT EXISTS "${venv_sphinx}")
    message(STATUS "Installing documentation requirements into ${venv}")
    file(REMOVE_RECURSE "${venv}")

    find_program(STDEXEC_UV_EXECUTABLE uv)
    if(STDEXEC_UV_EXECUTABLE)
      set(create_cmd "${STDEXEC_UV_EXECUTABLE}" venv "${venv}")
      set(install_cmd
          "${STDEXEC_UV_EXECUTABLE}"
          pip
          install
          --python
          "${venv_python}"
          -r
          "${requirements}")
    else()
      find_package(Python3 REQUIRED COMPONENTS Interpreter)
      set(create_cmd "${Python3_EXECUTABLE}" -m venv "${venv}")
      set(install_cmd "${venv_python}" -m pip install -r "${requirements}")
    endif()

    execute_process(
      COMMAND ${create_cmd}
      RESULT_VARIABLE result
      OUTPUT_VARIABLE output
      ERROR_VARIABLE output)
    if(NOT result EQUAL 0)
      message(
        FATAL_ERROR
          "Failed to create a Python virtual environment in ${venv}:\n${output}\n"
          "Install `uv` or your distribution's python3-venv package, or "
          "configure with -DSTDEXEC_INSTALL_DOCS_REQUIREMENTS=OFF and provide "
          "sphinx-build (with the packages in ${requirements}) yourself.")
    endif()

    execute_process(
      COMMAND ${install_cmd}
      RESULT_VARIABLE result
      OUTPUT_VARIABLE output
      ERROR_VARIABLE output)
    if(NOT result EQUAL 0)
      message(
        FATAL_ERROR
          "Failed to install the documentation requirements:\n${output}")
    endif()

    if(NOT EXISTS "${venv_sphinx}")
      message(
        FATAL_ERROR "${requirements} did not install sphinx-build into ${venv}."
      )
    endif()

    file(WRITE "${stamp}" "${requirements_hash}\n")
  endif()

  set(SPHINX_EXECUTABLE
      "${venv_sphinx}"
      CACHE FILEPATH "Path to sphinx-build executable" FORCE)
endfunction()
