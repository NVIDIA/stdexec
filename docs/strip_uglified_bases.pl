#=============================================================================
# Copyright 2026 NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#=============================================================================
#
# Post-processes Doxygen's XML output so that Breathe does not show
# implementation details in the reference docs. Removes every
# <basecompoundref> and <derivedcompoundref> element whose text names an
# uglified (double-underscore) type, so that, e.g., `env` is not shown as
# deriving from `__tuple<...>`.
#
# Usage: perl strip_uglified_bases.pl <doxygen-xml-dir>

use strict;
use warnings;
use File::Glob qw(bsd_glob);

my $dir = shift or die "usage: $0 <doxygen-xml-dir>\n";

# bsd_glob, unlike glob, does not split the pattern on whitespace, and the
# build directory may contain spaces.
for my $file (bsd_glob("$dir/*.xml")) {
    open my $in, '<', $file or die "$file: $!";
    my $text = do { local $/; <$in> };
    close $in;

    my $n = ($text =~ s{<(basecompoundref|derivedcompoundref)\b[^>]*>[^<]*__[^<]*</\1>[ \t]*\n?}{}g);
    next unless $n;

    open my $out, '>', $file or die "$file: $!";
    print {$out} $text;
    close $out;
}
