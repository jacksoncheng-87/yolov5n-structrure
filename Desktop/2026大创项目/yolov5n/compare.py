#!/usr/bin/env python3
# 比较两个只包含整数的 txt 文件（按顺序），找出所有差异
import argparse
import sys
from itertools import zip_longest

class Logger(object):
    def __init__(self, filename=None):
        self.terminal = sys.stdout
        self.log = open(filename, "w") if filename else None

    def write(self, message):
        self.terminal.write(message)
        if self.log:
            self.log.write(message)
            self.log.flush()

    def flush(self):
        self.terminal.flush()
        if self.log:
            self.log.flush()

def ints_from_file(path):
    with open(path, "r") as f:
        for line_idx, line in enumerate(f, 1):
            for tok in line.split():
                if tok:
                    yield (line_idx, int(tok))

def compare_files(a_path, b_path):
    diff_count = 0
    diff_lines = set()
    idx = 0

    print(f"开始比较 {a_path} 和 {b_path} ...")

    for pair in zip_longest(ints_from_file(a_path), ints_from_file(b_path), fillvalue=None):
        a_item, b_item = pair
        if a_item is None:
            b_line, b_val = b_item
            print(f"{b_path} 比 {a_path} 多出数据 -> 全局第 {idx} 个：{b_path} (行 {b_line}): {b_val}")
            diff_count += 1
            diff_lines.add(b_line)
        elif b_item is None:
            a_line, a_val = a_item
            print(f"{a_path} 比 {b_path} 多出数据 -> 全局第 {idx} 个：{a_path} (行 {a_line}): {a_val}")
            diff_count += 1
            diff_lines.add(a_line)
        else:
            a_line, a_val = a_item
            b_line, b_val = b_item
            if a_val != b_val:
                print(f"不同：全局第 {idx} 个整数不相等 -> {a_path} (行 {a_line}): {a_val}, {b_path} (行 {b_line}): {b_val}")
                diff_count += 1
                diff_lines.update([a_line, b_line])
        idx += 1

    if diff_count == 0:
        print("两个文件内容完全一致（按顺序逐整数比较）。")
        return 0
    else:
        sorted_lines = sorted(diff_lines)
        print(f"比较结束，共发现 {diff_count} 处不同（含长度差异）。")
        print(f"出现差异的行号（去重后升序）：{sorted_lines}")
        return 1

def main():
    p = argparse.ArgumentParser(description="按整数逐项比较两个 txt 文件（按出现顺序），找出所有差异及行号")
    p.add_argument("file_a")
    p.add_argument("file_b")
    p.add_argument("--log", help="可选：将输出保存到指定的日志文件路径")
    args = p.parse_args()

    # 如果指定了 log 参数，重定向 stdout
    if args.log:
        sys.stdout = Logger(args.log)

    rc = compare_files(args.file_a, args.file_b)
    sys.exit(rc)

if __name__ == "__main__":
    main()