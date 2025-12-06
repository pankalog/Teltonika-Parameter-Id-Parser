#!/usr/bin/env python
"""
Recursively crawl Teltonika AVL MediaWiki pages starting from one or more root
pages, follow Template: links, fetch their edit textareas, and parse AVL
parameter tables into:

- CSV (comma-delimited)
- pipe-delimited text
- Markdown table

Requirements:
    pip install requests lxml wikitextparser pandas openai
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import quote
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
import logging
import hashlib

import ollama
import requests
import pandas as pd
import wikitextparser as wtp
from lxml import html as lxml_html
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("parser.log", mode='w'), logging.StreamHandler()])


# ---------- CONFIG ----------

BASE_URL = "https://wiki.teltonika-gps.com"

# Starting pages (just titles, without /index.php?title= etc.)
# This is your FMC003 page; add more device pages here if you like.
START_TITLES = [
    "FMC003_Teltonika_Data_Sending_Parameters_ID",
    "Template:Teltonika_Data_Sending_Parameters_ID"
]

OUTPUT_CSV = "avl_parameters_all.csv"
OUTPUT_PIPE = "avl_parameters_all_pipe.txt"
OUTPUT_MD = "avl_parameters_all.md"


# ---------- HTTP + RECURSION ----------

session = requests.Session()
session.headers.update({
    "User-Agent": "Teltonika-AVL-Scraper/1.0 (+python; non-malicious)"
    # If you need auth (cookies), add them here.
})


def title_to_url(title: str) -> str:
    """
    Build the ?action=edit URL for a given page title.
    Example: 'Template:AVL_ID_HW_list_CMU' ->
             'https://wiki.teltonika-gps.com/index.php?title=Template:AVL_ID_HW_list_CMU&action=edit'
    """
    # MediaWiki likes spaces as underscores in titles
    title = title.replace(" ", "_")
    encoded_title = quote(title, safe=":_")  # keep ':' and '_' unescaped
    return f"{BASE_URL}/index.php?title={encoded_title}&action=edit"


def fetch_edit_html(title: str) -> str | None:
    """Fetch the edit page HTML for a given title. Returns HTML text or None on error."""
    url = title_to_url(title)
    logging.info(f"FETCH: {url}")
    try:
        resp = session.get(url, timeout=20)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as e:
        logging.error(f"Failed to fetch {url} -> {e}")
        return None


def extract_textarea_and_templates_from_html(html_text: str):
    """
    From the edit HTML:
    - Extract the wikitext from <textarea id="wpTextbox1">  (may be empty/None if not present)
    - Extract any Template: links from the HTML (anchor @title starting with 'Template:')

    Returns: (textarea_text: str | None, template_titles: set[str])
    where template_titles are page titles like 'Template:AVL_ID_HW_list_CMU' (spaces preserved).
    """
    tree = lxml_html.fromstring(html_text)

    # Grab textarea content (raw MediaWiki source)
    textarea_nodes = tree.xpath('//textarea[@id="wpTextbox1"]')
    if textarea_nodes:
        textarea_text = textarea_nodes[0].text or ""
    else:
        textarea_text = None

    # Grab all <a> with title attribute starting with "Template:"
    template_titles = set()
    for a in tree.xpath('//a[starts-with(@title, "Template:")]'):
        t = a.get("title", "").strip()
        if t:
            template_titles.add(t)

    return textarea_text, template_titles


def extract_template_titles_from_wikitext(wiki_text: str) -> set[str]:
    """
    From raw wikitext, extract template transclusions and map them to Template: page titles.

    E.g. {{AVL ID HW list with DIN3}} -> 'Template:AVL ID HW list with DIN3'
    If the template name already starts with 'Template:', keep it.
    """
    parsed = wtp.parse(wiki_text)
    titles: set[str] = set()

    for t in parsed.templates:
        name = (t.name or "").strip()
        if not name:
            continue
        if name.startswith("Template:"):
            full = name
        else:
            full = f"Template:{name}"
        titles.add(full)

    return titles


def crawl_all_pages(start_titles: list[str]) -> dict[str, str]:
    """
    Recursively crawl starting from the given titles.

    For each page:
    - Fetch ?action=edit HTML
    - Extract textarea wikitext (if any)
    - From HTML: collect Template: links
    - From wikitext: collect templates used in {{...}}
    - Recursively visit each discovered template (once)

    Returns:
        dict[title] = wikitext (only for pages where we found a textarea)
    """
    to_visit = list(start_titles)
    seen: set[str] = set()
    title_to_wikitext: dict[str, str] = {}

    while to_visit:
        title = to_visit.pop()
        if title in seen:
            continue
        seen.add(title)

        html_text = fetch_edit_html(title)
        if not html_text:
            continue

        textarea_text, templates_from_html = extract_textarea_and_templates_from_html(html_text)

        if textarea_text is not None:
            # Store the wikitext for parsing tables later
            title_to_wikitext[title] = textarea_text

            # Also get templates referenced inside the wikitext itself
            templates_from_wikitext = extract_template_titles_from_wikitext(textarea_text)
        else:
            templates_from_wikitext = set()

        # Union of templates from HTML + wikitext
        all_templates = templates_from_html | templates_from_wikitext

        # Canonicalize titles: MediaWiki treats spaces and underscores similarly; keep spaces here
        for t in sorted(all_templates):
            if t not in seen:
                to_visit.append(t)

        logging.info(f"CRAWL: {title} -> {len(all_templates)} templates, "
              f"{'has' if textarea_text is not None else 'no'} textarea")

    return title_to_wikitext


# ---------- TABLE PARSING (your existing logic) ----------

def clean_cell_text(cell) -> str:
    """
    Normalize a table cell into clean plain text.

    - Accepts anything (string, None, etc.)
    - Removes wiki markup / templates / links
    - Strips HTML comments
    - Normalizes whitespace (but keeps newlines)
    """
    if cell is None:
        txt = ""
    else:
        txt = str(cell)

    # Strip HTML comments
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)

    # Make sure <br> becomes newlines before plain_text
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.I)

    # Use wikitextparser to strip wiki markup
    plain = wtp.parse(txt).plain_text()

    # Normalize whitespace:
    # - Keep '\n' as line breaks inside cells
    # - Collapse multiple spaces
    plain = plain.replace("\xa0", " ")  # non-breaking space
    # Trim spaces around newlines
    plain = re.sub(r"[ \t]*\n[ \t]*", "\n", plain)

    # Collapse multiple spaces (but don't touch newlines)
    def _collapse_spaces(segment: str) -> str:
        return re.sub(r"[ \t]{2,}", " ", segment)

    segments = [_collapse_spaces(seg) for seg in plain.split("\n")]
    plain = "\n".join(segments)

    return plain.strip("| \t\r")


def is_avl_table(header_cells) -> bool:
    """
    Decide if a table looks like an AVL parameter table:
    checks if first header cell starts with 'Property ID in AVL packet'.
    """
    if not header_cells:
        return False
    first = clean_cell_text(header_cells[0])
    return first.startswith("Property ID in AVL packet")


def extract_tables_to_df(wiki_text: str) -> pd.DataFrame:
    """
    Parse all relevant AVL tables from the MediaWiki text into a single DataFrame.
    """
    parsed = wtp.parse(wiki_text)
    all_rows = []

    # Canonical column names for the final DF
    cols = [
        "Property ID in AVL packet",
        "Property Name",
        "Bytes",
        "Type",
        "Min",
        "Max",
        "Multiplier",
        "Units",
        "Description",
        "HW Support",
        "Parameter Group",
    ]
    n_cols = len(cols)

    for table in parsed.tables:
        data = table.data()
        if not data:
            continue

        header_raw = data[0]
        if not is_avl_table(header_raw):
            continue  # skip unrelated tables

        # Some tables have a second header row with Min/Max labels; skip it if present
        start_row = 1
        if len(data) > 1:
            row2_clean = [clean_cell_text(c).lower() for c in data[1]]
            if "min" in row2_clean and "max" in row2_clean:
                start_row = 2

        # Actual data rows
        for row in data[start_row:]:
            cells = [clean_cell_text(c) for c in row]

            # Skip completely empty rows
            if not "".join(cells).strip():
                continue

            # Normalize length to exactly expected column count
            if len(cells) < n_cols:
                cells = cells + [""] * (n_cols - len(cells))
            elif len(cells) > n_cols:
                cells = cells[:n_cols]

            all_rows.append(cells)

    df = pd.DataFrame(all_rows, columns=cols)

    # Drop duplicate header rows that may appear as data
    mask_header_dupe = df["Property Name"] == "Property Name"
    df = df[~mask_header_dupe].reset_index(drop=True)

    return df


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame as standard comma-separated CSV."""
    df.to_csv(path, index=False, encoding="utf-8")
    logging.info(f"[OK] CSV written -> {path}")


def write_pipe(df: pd.DataFrame, path: Path) -> None:
    """
    Write DataFrame as pipe-delimited text:
    - Header row: col1|col2|...
    - Data rows:  v1|v2|...
    - Newlines inside cells become '\n' literal
    """
    def escape_pipe_field(value):
        if pd.isna(value):
            return ""
        value = str(value)
        value = value.replace("\n", "\\n")
        return value

    with path.open("w", encoding="utf-8") as f:
        # Header
        header = "|".join(df.columns)
        f.write(header + "\n")

        # Rows
        for _, row in df.iterrows():
            escaped = [escape_pipe_field(v) for v in row]
            f.write("|".join(escaped) + "\n")

    logging.info(f"[OK] Pipe-delimited written -> {path}")


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    """
    Write DataFrame as a single Markdown table:
    - Newlines inside cells become '<br>' for readability
    - '|' inside cells are escaped as '\\|'
    """
    def md_escape(value):
        if pd.isna(value):
            return ""
        value = str(value)
        # Newlines within a cell become HTML line breaks
        value = value.replace("\n", "<br>")
        # Escape pipe characters
        value = value.replace("|", r"\|")
        return value

    with path.open("w", encoding="utf-8") as f:
        cols = list(df.columns)

        # Header row
        header = "| " + " | ".join(cols) + " |"
        f.write(header + "\n")

        # Separator row
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        f.write(sep + "\n")

        # Data rows
        for _, row in df.iterrows():
            vals = [md_escape(v) for v in row]
            line = "| " + " | ".join(vals) + " |"
            f.write(line + "\n")

    logging.info(f"[OK] Markdown table written -> {path}")


def process_row_with_openai(row: pd.Series) -> dict:
    """
    Process a single row with OpenAI to generate Java parser and field.
    """
    # Exclude columns that are not needed for code generation to reduce token count
    cols_to_send = [col for col in row.index if col not in ['HW Support', 'Parameter Group']]
    row_json = row[cols_to_send].to_json(orient="index")
    prompt = f"""
Given the following Teltonika AVL parameter data as a JSON object:
{row_json}

Perform the following tasks:
1.  Generate a Java parser in the form of a `Function<io.netty.buffer.ByteBuf, T>` where `T` is the parsed type.
2.  Generate a `public static final` field declaration for a `TeltonikaValueDescriptor` using the following constructor:
    `public TeltonikaValueDescriptor(Class<T> type, int length, Function<ByteBuf, T> parser, int avlId, String name, String avlType, Long min, Long max, Long multiplier, String units, String description, String hwSupport, String parameterGroup, ValueConstraint... constraints)`

Return the response as a JSON object with two keys: "parser" and "java_field".
"""
    try:
        logging.info(f"Sending parameter to Ollama: {row['Property ID in AVL packet']}")
        completion = ollama.chat(
            model="gpt-oss:20b",
            messages=[
                {"role": "system", "content": "You are a Java expert specializing in data parsing. You handle JSON object inputs and provide JSON object outputs."},
                {"role": "user", "content": prompt}
            ],
            format="json",
        )
        response_data = completion['message']['content']
        import json
        parsed_response = json.loads(response_data)
        logging.info(f"Received response for parameter: {row['Property ID in AVL packet']}")

        if isinstance(parsed_response, dict) and "parser" in parsed_response and "java_field" in parsed_response:
            return parsed_response

        logging.error(f"Ollama response was not in the expected format. Got: {response_data}")
        return {"parser": "", "java_field": ""}

    except Exception as e:
        logging.error(f"Error processing row with Ollama: {e}")
        logging.exception("Exception details:")
        raise


def process_with_ollama_sync(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process the DataFrame with Ollama synchronously, one row at a time.
    """
    results = []
    for index, row in df.iterrows():
        try:
            result = process_row_with_openai(row)
            results.append(result)
            logging.info(f"Completed processing row {index + 1}/{len(df)}...")
        except Exception as e:
            logging.error(f"Row {index + 1} generated an exception: {e}")
            results.append({"parser": "", "java_field": ""})

    results_df = pd.DataFrame(results)
    return pd.concat([df.reset_index(drop=True), results_df], axis=1)


# ---------- MAIN ----------

def main():
    csv_path = Path(OUTPUT_CSV)
    pipe_path = Path(OUTPUT_PIPE)
    md_path = Path(OUTPUT_MD)

    logging.info("=== CRAWLING PAGES RECURSIVELY ===")
    logging.info(f"Start titles: {START_TITLES}")

    title_to_wikitext = crawl_all_pages(START_TITLES)

    if not title_to_wikitext:
        logging.warning("No pages with textareas were retrieved. Nothing to parse.")
        return

    all_dfs = []

    for title, wiki_text in sorted(title_to_wikitext.items()):
        logging.info(f"\nPARSING tables from: {title}")
        # Remove big HTML comments (just in case some wikitext includes them)
        wiki_text_no_comments = re.sub(r"<!--[\s\S]*?-->", "", wiki_text)
        df = extract_tables_to_df(wiki_text_no_comments)

        if df.empty:
            logging.info("  (no AVL tables found)")
            continue

        # Keep track of which page each row came from
        df.insert(0, "Source page", title)
        logging.info(f"  Extracted {len(df)} rows.")
        all_dfs.append(df)

    if not all_dfs:
        logging.warning("No AVL parameter tables found in any crawled page.")
        return

    df_all = pd.concat(all_dfs, ignore_index=True)
    # df_all.drop_duplicates(keep="first", inplace=True)
    df_all.drop_duplicates(subset=["Property ID in AVL packet"], keep="first", inplace=True)
    df_all.reset_index(drop=True, inplace=True)

    df_all.drop(columns=["Source page"], inplace=True)

    # Convert 'Property ID in AVL packet' to numeric for sorting
    df_all["Property ID in AVL packet"] = pd.to_numeric(df_all["Property ID in AVL packet"])

    logging.info(f"\nTOTAL rows across all pages: {len(df_all)}")
    logging.info(f"Columns: {list(df_all.columns)}")

    df_all = process_with_ollama_sync(df_all)

    write_csv(df_all, csv_path)
    write_pipe(df_all, pipe_path)
    write_markdown(df_all, md_path)


if __name__ == "__main__":
    load_dotenv()
    # if "OPENAI_API_KEY" not in os.environ:
    #     raise ValueError("OPENAI_API_KEY environment variable not set")
    # client = OpenAI(
    #     base_url="http://localhost:11434/v1",
    #     api_key="ollama",  # required, but can be anything
    #     max_retries=0,
    #     timeout=360.0,
    # )
    main()