# =============================================================================
# Copyright 2023 NVIDIA Corporation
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

find_package(Doxygen REQUIRED)

# Install the Python packages that Sphinx needs (see requirements.txt) into a
# virtual environment in the build tree, and use its sphinx-build. This is
# skipped if the user has chosen a sphinx-build of their own.
option(STDEXEC_INSTALL_DOCS_REQUIREMENTS
       "Install the documentation's Python requirements into the build tree" ON)
set(STDEXEC_DOCS_VENV "${CMAKE_BINARY_DIR}/docs-venv")
if(STDEXEC_INSTALL_DOCS_REQUIREMENTS
   AND (NOT SPHINX_EXECUTABLE OR SPHINX_EXECUTABLE MATCHES
                                 "^${STDEXEC_DOCS_VENV}/"))
  include(${CMAKE_CURRENT_SOURCE_DIR}/InstallDocsRequirements.cmake)
  stdexec_install_docs_requirements(
    "${STDEXEC_DOCS_VENV}" "${CMAKE_CURRENT_SOURCE_DIR}/requirements.txt")
endif()

find_package(Sphinx REQUIRED)

# Find all the public headers
set(STDEXEC_PUBLIC_HEADER_DIR ${CMAKE_SOURCE_DIR}/include)
file(GLOB_RECURSE STDEXEC_PUBLIC_HEADERS ${STDEXEC_PUBLIC_HEADER_DIR}/*.hpp)

# Doxygen's INPUT tag accepts whitespace-separated, individually-quoted paths.
# CMake serializes lists with ';', which Doxygen would treat as part of a single
# path, so we explicitly quote each entry and join with a space here. (The
# corresponding line in Doxyfile.in must NOT wrap @DOXYGEN_INPUT_DIR@ in another
# layer of quotes.)
string(JOIN " " DOXYGEN_INPUT_DIR "\"${PROJECT_SOURCE_DIR}/include\""
       "\"${CMAKE_CURRENT_BINARY_DIR}\"")
string(
  JOIN " " DOXYGEN_EXCLUDE_DIR "\"${PROJECT_SOURCE_DIR}/include/execpools\""
  "\"${PROJECT_SOURCE_DIR}/include/tbbexec\""
  "\"${PROJECT_SOURCE_DIR}/include/asioexec\"")
set(DOXYGEN_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/build/doxygen)
set(DOXYGEN_INDEX_FILE ${DOXYGEN_OUTPUT_DIR}/xml/index.xml)
set(DOXYFILE_IN ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in)
set(DOXYFILE_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)

# Doxygen INPUT_FILTER that hyperlinks [exec.*] working-draft stable names in
# the comments to the corresponding sections on https://eel.is/c++draft.
set(DOXYGEN_INPUT_FILTER
    "perl ${CMAKE_CURRENT_SOURCE_DIR}/eelis_link_filter.pl")

# Find the location of stddef.h
execute_process(
  COMMAND echo "#include <stddef.h>"
  COMMAND c++ -xc -dI -E -
  COMMAND grep -oP "/usr/.*(?=/stddef\.h)"
  COMMAND tail -n 1
  OUTPUT_VARIABLE STDDEF_INCLUDE_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE)
message(STATUS "<stddef.h> include path: ${STDDEF_INCLUDE_PATH}")

# Replace variables inside @@ with the current values
configure_file(${DOXYFILE_IN} ${DOXYFILE_OUT} @ONLY)

# Doxygen won't create this for us
file(MAKE_DIRECTORY ${DOXYGEN_OUTPUT_DIR})

# Only regenerate Doxygen when the Doxyfile or public headers change
add_custom_command(
  OUTPUT ${DOXYGEN_INDEX_FILE}
  DEPENDS ${STDEXEC_PUBLIC_HEADERS}
          ${CMAKE_CURRENT_SOURCE_DIR}/strip_uglified_bases.pl
  COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYFILE_OUT}
  # Hide uglified base classes (e.g. env : __tuple<...>) from the reference
  COMMAND perl ${CMAKE_CURRENT_SOURCE_DIR}/strip_uglified_bases.pl
          ${DOXYGEN_OUTPUT_DIR}/xml
  MAIN_DEPENDENCY ${DOXYFILE_OUT}
  ${DOXYFILE_IN}
  COMMENT "Generating docs"
  VERBATIM)

# Nice named target so we can run the job easily
add_custom_target(Doxygen ALL DEPENDS ${DOXYGEN_INDEX_FILE})

set(SPHINX_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/source)
set(SPHINX_BUILD ${PROJECT_BINARY_DIR}/docs)
set(SPHINX_INDEX_FILE ${SPHINX_BUILD}/index.html)

file(GLOB_RECURSE STDEXEC_DOCUMENTATION_SOURCE_FILES CONFIGURE_DEPENDS
     ${SPHINX_SOURCE}/*.rst ${SPHINX_SOURCE}/*.md)

# Only regenerate Sphinx when: - Doxygen has rerun - Our doc files have been
# updated - The Sphinx config has been updated
add_custom_command(
  OUTPUT ${SPHINX_INDEX_FILE}
  COMMAND
    ${SPHINX_EXECUTABLE} -b html
    # Tell Breathe where to find the Doxygen output
    -Dbreathe_projects.stdexec=${DOXYGEN_OUTPUT_DIR}/xml ${SPHINX_SOURCE}
    ${SPHINX_BUILD}
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS # Other docs files you want to track should go here (or in some
          # variable)
          ${STDEXEC_DOCUMENTATION_SOURCE_FILES} ${DOXYGEN_INDEX_FILE}
  MAIN_DEPENDENCY ${SPHINX_SOURCE}/conf.py
  COMMENT "Generating documentation with Sphinx")

# Nice named target so we can run the job easily
add_custom_target(docs ALL DEPENDS ${SPHINX_INDEX_FILE})

# Add an install target to install the docs
install(DIRECTORY ${SPHINX_BUILD} DESTINATION ${CMAKE_INSTALL_DOCDIR})
