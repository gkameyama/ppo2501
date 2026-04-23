#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd


REQUIRED_COLS = ["cut", "SAMPLENUMBER", "RT", "AGE", "chk"]
SHORTAGE_COLUMNS = ["RT", "AGE", "要求件数", "抽出件数", "不足件数"]
OUTPUT_PREFIX = "ppo2501"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            '指定したCSVから条件に合う行を RT / AGE ごとに抽出し、Flag 列へ "iki" を付与します。'
        )
    )
    parser.add_argument(
        "data",
        nargs="?",
        default="data.csv",
        help="抽出元CSV。省略時は data.csv",
    )
    parser.add_argument(
        "--wari",
        default="wari.csv",
        help="件数定義CSV。省略時は wari.csv",
    )
    parser.add_argument(
        "--out",
        help="処理後CSVの出力先。指定しない場合は ppo2501_output_MMDDHHMM.csv",
    )
    parser.add_argument(
        "--shortage",
        help="不足一覧CSVの出力先。指定しない場合は ppo2501_shortage_MMDDHHMM.csv",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="乱数シード。指定しない場合、実行ごとに結果が変わります。",
    )
    return parser


def build_timestamp() -> str:
    return datetime.now().strftime("%m%d%H%M")


def default_output_path(base_dir: Path, kind: str, timestamp: str) -> Path:
    return base_dir / f"{OUTPUT_PREFIX}_{kind}_{timestamp}.csv"


def is_empty_cut(value: object) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def normalize_key(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def ensure_required_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLS if column not in df.columns]
    if missing:
        raise ValueError(f"入力CSVに必須列がありません: {', '.join(missing)}")


def ensure_flag_column(df: pd.DataFrame) -> None:
    if "Flag" not in df.columns:
        df["Flag"] = ""


def parse_wari(wari_df: pd.DataFrame) -> Tuple[Dict[str, int], List[str]]:
    errors: List[str] = []
    required = ["AGE", "件数"]
    missing = [column for column in required if column not in wari_df.columns]
    if missing:
        raise ValueError(f"WARI.csv に必須列がありません: {', '.join(missing)}")

    wari_map: Dict[str, int] = {}
    for index, row in wari_df.iterrows():
        row_no = index + 2
        age = normalize_key(row["AGE"])

        if age in wari_map:
            errors.append(
                f"[WARI重複] {row_no}行目 AGE={age!r} は重複しています。最初の件数を採用します。"
            )
            continue

        raw_count = row["件数"]
        try:
            count = int(raw_count)
        except (TypeError, ValueError):
            errors.append(
                f"[WARI件数不正] {row_no}行目 AGE={age!r} の件数 {raw_count!r} は整数ではないため 0 扱いにします。"
            )
            count = 0

        if count < 0:
            errors.append(
                f"[WARI件数不正] {row_no}行目 AGE={age!r} の件数 {count} は負数のため 0 扱いにします。"
            )
            count = 0

        wari_map[age] = count

    return wari_map, errors


def normalize_flag_tokens(value: object) -> List[str]:
    if pd.isna(value) or value is None:
        return []

    text = str(value).strip()
    if not text:
        return []

    return [token.strip() for token in text.split(",") if token.strip()]


def append_iki_flag(value: object) -> str:
    tokens = normalize_flag_tokens(value)
    if "iki" not in tokens:
        tokens.append("iki")
    return ",".join(tokens)


def select_indices_with_priority(
    pool: pd.DataFrame,
    required_count: int,
    rng: random.Random,
) -> List[int]:
    if required_count <= 0 or pool.empty:
        return []

    selected: List[int] = []
    remaining = required_count
    chk_numeric = pd.to_numeric(pool["chk"], errors="coerce")
    unique_chk = sorted(chk_numeric.dropna().unique())

    for chk_val in unique_chk:
        if remaining <= 0:
            break

        candidates = list(pool.index[chk_numeric.eq(chk_val)])
        if not candidates:
            continue

        take = min(len(candidates), remaining)
        chosen = rng.sample(candidates, take) if len(candidates) > take else candidates
        selected.extend(chosen)
        remaining -= take

    return selected


def detect_undefined_chkbd(
    data_df: pd.DataFrame,
    defined_chkbd: Dict[str, int],
    target_cats: List[int],
) -> List[str]:
    target_mask = data_df["cut"].apply(is_empty_cut) & data_df["RT"].isin(target_cats)
    age_values = (
        data_df.loc[target_mask, "AGE"]
        .map(normalize_key)
        .drop_duplicates()
        .tolist()
    )
    return sorted(age for age in age_values if age not in defined_chkbd)


def write_output_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_shortage_csv(
    shortage_rows: Sequence[Tuple[int, str, int, int, int]],
    path: Path,
) -> None:
    shortage_df = pd.DataFrame(shortage_rows, columns=SHORTAGE_COLUMNS)
    write_output_csv(shortage_df, path)


def main(argv: Sequence[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv))

    data_path = Path(args.data)
    wari_path = Path(args.wari)
    timestamp = build_timestamp()
    base_dir = data_path.parent if str(data_path.parent) != "" else Path(".")
    out_path = Path(args.out) if args.out else default_output_path(base_dir, "output", timestamp)
    shortage_path = (
        Path(args.shortage)
        if args.shortage
        else default_output_path(base_dir, "shortage", timestamp)
    )

    rng = random.Random(args.seed)

    try:
        data_df = pd.read_csv(data_path)
        wari_df = pd.read_csv(wari_path)
    except Exception as exc:
        print(f"ファイル読み込みエラー: {exc}", file=sys.stderr)
        return 2

    TARGET_CATS = sorted(data_df["RT"].dropna().unique())

    try:
        ensure_required_columns(data_df)
        ensure_flag_column(data_df)
        wari_map, errors = parse_wari(wari_df)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    for age in detect_undefined_chkbd(data_df, wari_map, TARGET_CATS):
        errors.append(
            f"[WARI未定義] AGE={age!r} は WARI.csv に存在しないため、要求件数 0 として扱います。"
        )
        wari_map[age] = 0

    shortage_rows: List[Tuple[int, str, int, int, int]] = []
    empty_cut_mask = data_df["cut"].apply(is_empty_cut)

    for cat in TARGET_CATS:
        cat_df = data_df.loc[empty_cut_mask & data_df["RT"].eq(cat)]

        for age, required_count in wari_map.items():
            if required_count <= 0:
                continue

            pool = cat_df.loc[cat_df["AGE"].map(normalize_key).eq(age)]
            selected_indices = select_indices_with_priority(pool, required_count, rng)

            for index in selected_indices:
                data_df.at[index, "Flag"] = append_iki_flag(data_df.at[index, "Flag"])

            extracted_count = len(selected_indices)
            shortage_count = max(0, required_count - extracted_count)
            if shortage_count > 0:
                shortage_rows.append(
                    (cat, age, required_count, extracted_count, shortage_count)
                )

    for error in errors:
        print(error)

    try:
        write_output_csv(data_df, out_path)
        write_shortage_csv(shortage_rows, shortage_path)
    except Exception as exc:
        print(f"ファイル出力エラー: {exc}", file=sys.stderr)
        return 2

    print(f"output: {out_path}")
    print(f"shortage: {shortage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))