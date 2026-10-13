#!/usr/bin/env bash
# 统一测试文本：War and Peace（和 proposal 里的预实验一致）
set -euo pipefail
cd "$(dirname "$0")"
[ -f war_and_peace.txt ] || curl -sSL https://www.gutenberg.org/cache/epub/2600/pg2600.txt -o war_and_peace.txt
wc -c war_and_peace.txt
