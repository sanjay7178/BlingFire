# /// script
# dependencies = [
#   "blingfire",
#   "datasets",
#   "wtpsplit",
#   "torch",
#   "pandas",
#   "tqdm",
#   "typer",
#   "datasets",
# ]
# ///

import itertools
import importlib.util
import json
import os
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path
from collections import defaultdict
from typing import Any, Callable

import pandas as pd
from blingfire import (
    free_model,
    load_model,
    text_to_sentences_and_offsets,
    text_to_sentences_with_model,
)
from datasets import load_dataset
from tqdm import tqdm

from wtpsplit.evaluation import (
  evaluate_sentences,
)
from wtpsplit.utils import Constants
from wtpsplit import SaT

SBD_MODEL_PATH = Path(__file__).resolve().parent / "ldbsrc" / "ldb" / "sbd.bin"
UD_SCRIPT_PATH = Path(__file__).resolve().parent / "universal_depedencies.py"
_SBD_MODEL_HANDLE = None
_UD_GITHUB_INDEX = None
_SAT_MODEL = None


def _get_sbd_model_handle():
  global _SBD_MODEL_HANDLE
  if _SBD_MODEL_HANDLE is None and SBD_MODEL_PATH.exists():
      _SBD_MODEL_HANDLE = load_model(str(SBD_MODEL_PATH))
  return _SBD_MODEL_HANDLE


def _free_sbd_model_handle():
  global _SBD_MODEL_HANDLE
  if _SBD_MODEL_HANDLE is not None:
      free_model(_SBD_MODEL_HANDLE)
      _SBD_MODEL_HANDLE = None


def _get_sat_model():
  global _SAT_MODEL
  if _SAT_MODEL is None:
      # Use the wtpsplit canonical id for the model family.
      _SAT_MODEL = SaT("sat-3l-sm" ,ort_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
  return _SAT_MODEL


def _get_ud_github_index():
  global _UD_GITHUB_INDEX
  if _UD_GITHUB_INDEX is not None:
      return _UD_GITHUB_INDEX

  if not UD_SCRIPT_PATH.exists():
      raise FileNotFoundError(f"Missing UD script at {UD_SCRIPT_PATH}")

  spec = importlib.util.spec_from_file_location("ud_script", str(UD_SCRIPT_PATH))
  if spec is None or spec.loader is None:
      raise RuntimeError(f"Unable to load UD script from {UD_SCRIPT_PATH}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)

  _UD_GITHUB_INDEX = (module._PREFIX, module._UD_DATASETS)
  return _UD_GITHUB_INDEX


def _extract_sentences_from_conllu(conllu_text: str) -> list[str]:
  sentences: list[str] = []
  current_text: str | None = None
  current_tokens: list[str] = []

  for raw_line in conllu_text.splitlines():
      line = raw_line.strip()
      if not line:
          if current_text:
              sentences.append(preprocess_sentence(current_text))
          elif current_tokens:
              sentences.append(preprocess_sentence(" ".join(current_tokens)))
          current_text = None
          current_tokens = []
          continue

      if line.startswith("#"):
          if line.startswith("# text = "):
              current_text = line[len("# text = ") :]
          continue

      cols = line.split("\t")
      if len(cols) < 2:
          continue

      token_id = cols[0]
      # Skip multi-word tokens and empty nodes in CoNLL-U.
      if "-" in token_id or "." in token_id:
          continue
      current_tokens.append(cols[1])

  if current_text:
      sentences.append(preprocess_sentence(current_text))
  elif current_tokens:
      sentences.append(preprocess_sentence(" ".join(current_tokens)))

  return [s for s in sentences if s]


def _load_ud_sentences_from_github(config: str) -> list[str]:
  prefix, ud_datasets = _get_ud_github_index()
  if config not in ud_datasets:
      raise KeyError(f"Unknown UD config: {config}")

  test_split = ud_datasets[config].get("test")
  if test_split is None:
      return []

  addresses = test_split if isinstance(test_split, list) else [test_split]
  sentences: list[str] = []
  for address in addresses:
      url = f"{prefix}{address}"
      with urllib.request.urlopen(url) as response:
          conllu_text = response.read().decode("utf-8")
      sentences.extend(_extract_sentences_from_conllu(conllu_text))
  return sentences


# rule based segmentation based on https://stackoverflow.com/a/31505798, works surprisingly well
def split_sentences(
  text: str, min_sentence_len: int = 20, retain_format: bool = False
) -> list[tuple[str, int, int]]:
  """
  the text may not contain substrings "<prd>" or "<stop>"
  """
  alphabets = r"([A-Za-z])"
  prefixes = r"(Mr|St|Mrs|Ms|Dr)[.]"
  suffixes = r"(Inc|Ltd|Jr|Sr|Co)"
  starters = r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"  # noqa: E501
  acronyms = r"([A-Z][.][A-Z][.](?:[A-Z][.])?)"
  websites = r"[.](com|net|org|io|gov|edu|me)"
  digits = r"([0-9])"
  multiple_dots = r"\.{2,}"

  # fmt: off
  if retain_format:
      text = text.replace("\n","<nel><stop>")
  else:
      text = text.replace("\n"," ")

  text = re.sub(prefixes,"\\1<prd>", text)
  text = re.sub(websites,"<prd>\\1", text)
  text = re.sub(digits + "[.]" + digits,"\\1<prd>\\2",text)
  # text = re.sub(multiple_dots, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
  # TODO(theomonnom): need improvement for ""..." dots", check capital + next sentence should not be  # noqa: E501
  # small
  text = re.sub(multiple_dots, lambda match: "<prd>" * len(match.group(0)), text)
  if "Ph.D" in text:
      text = text.replace("Ph.D.","Ph<prd>D<prd>")
  text = re.sub(r"\s" + alphabets + "[.] "," \\1<prd> ",text)
  text = re.sub(acronyms+" "+starters,"\\1<stop> \\2",text)
  text = re.sub(alphabets + "[.]" + alphabets + "[.]" + alphabets + "[.]","\\1<prd>\\2<prd>\\3<prd>",text)  # noqa: E501
  text = re.sub(alphabets + "[.]" + alphabets + "[.]","\\1<prd>\\2<prd>",text)
  text = re.sub(r" "+suffixes+"[.] "+starters," \\1<stop> \\2",text)
  text = re.sub(r" "+suffixes+"[.]"," \\1<prd>",text)
  text = re.sub(r" " + alphabets + "[.]"," \\1<prd>",text)
  if "”" in text:
      text = text.replace(".”","”.")
  if "\"" in text:
      text = text.replace(".\"","\".")
  if "!" in text:
      text = text.replace("!\"","\"!")
  if "?" in text:
      text = text.replace("?\"","\"?")
  text = text.replace(".",".<stop>")
  text = text.replace("?","?<stop>")
  text = text.replace("!","!<stop>")
  text = text.replace("<prd>",".")
  # fmt: on

  if retain_format:
      text = text.replace("<nel>", "\n")
  splitted_sentences = text.split("<stop>")
  text = text.replace("<stop>", "")

  sentences: list[tuple[str, int, int]] = []

  buff = ""
  start_pos = 0
  end_pos = 0
  pre_pad = "" if retain_format else " "
  for match in splitted_sentences:
      if retain_format:
          sentence = match
      else:
          sentence = match.strip()
      if not sentence:
          continue

      buff += pre_pad + sentence
      end_pos += len(match)
      if len(buff) > min_sentence_len:
          sentences.append((buff[len(pre_pad) :], start_pos, end_pos))
          start_pos = end_pos
          buff = ""

  if buff:
      sentences.append((buff[len(pre_pad) :], start_pos, len(text) - 1))

  return sentences


def preprocess_sentence(sentence):
  # right-to-left-mark
  sentence = sentence.replace(chr(8207), "")

  return re.sub(
      r"\s+", " ", unicodedata.normalize("NFKC", sentence.lstrip("-").strip())
  )


def load_datasets(ersatz_path: str) -> dict[str, dict[str, set[str]]]:
  if os.path.exists("results.json"):
      with open("results.json", "r") as f:
          return json.load(f)
  results: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

  opus100_configs = [
      "af-en",
      "am-en",
      "an-en",
      "ar-de",
      "ar-en",
      "ar-fr",
      "ar-nl",
      "ar-ru",
      "ar-zh",
      "as-en",
      "az-en",
      "be-en",
      "bg-en",
      "bn-en",
      "br-en",
      "bs-en",
      "ca-en",
      "cs-en",
      "cy-en",
      "da-en",
      "de-en",
      "de-fr",
      "de-nl",
      "de-ru",
      "de-zh",
      "dz-en",
      "el-en",
      "en-eo",
      "en-es",
      "en-et",
      "en-eu",
      "en-fa",
      "en-fi",
      "en-fr",
      "en-fy",
      "en-ga",
      "en-gd",
      "en-gl",
      "en-gu",
      "en-ha",
      "en-he",
      "en-hi",
      "en-hr",
      "en-hu",
      "en-hy",
      "en-id",
      "en-ig",
      "en-is",
      "en-it",
      "en-ja",
      "en-ka",
      "en-kk",
      "en-km",
      "en-kn",
      "en-ko",
      "en-ku",
      "en-ky",
      "en-li",
      "en-lt",
      "en-lv",
      "en-mg",
      "en-mk",
      "en-ml",
      "en-mn",
      "en-mr",
      "en-ms",
      "en-mt",
      "en-my",
      "en-nb",
      "en-ne",
      "en-nl",
      "en-nn",
      "en-no",
      "en-oc",
      "en-or",
      "en-pa",
      "en-pl",
      "en-ps",
      "en-pt",
      "en-ro",
      "en-ru",
      "en-rw",
      "en-se",
      "en-sh",
      "en-si",
      "en-sk",
      "en-sl",
      "en-sq",
      "en-sr",
      "en-sv",
      "en-ta",
      "en-te",
      "en-tg",
      "en-th",
      "en-tk",
      "en-tr",
      "en-tt",
      "en-ug",
      "en-uk",
      "en-ur",
      "en-uz",
      "en-vi",
      "en-wa",
      "en-xh",
      "en-yi",
      "en-yo",
      "en-zh",
      "en-zu",
      "fr-nl",
      "fr-ru",
      "fr-zh",
      "nl-ru",
      "nl-zh",
      "ru-zh",
  ]
  for config in tqdm(opus100_configs, desc="opus100"):
      lang1, lang2 = config.split("-")
      try:
          opus100_ds = load_dataset("opus100", config, split="test")
      except Exception as e:
          print(f"Error loading dataset for {config}: {e}")
          continue
      results[lang1]["opus100"].update(
          [record[lang1] for record in opus100_ds["translation"]]
      )
      results[lang2]["opus100"].update(
          [record[lang2] for record in opus100_ds["translation"]]
      )

  ERSATZ_TEST_DATASETS = {
      "ar": "iwsltt2017.ar",
      "cs": "wmt20.cs-en.cs",
      "de": "wmt20.de-en.de",
      "en": "wsj.03-06.en",
      "es": "wmt13.es-en.es",
      "et": "wmt18.et-en.et",
      "fi": "wmt19.fi-en.fi",
      "fr": "wmt20.fr-de.fr",
      "gu": "wmt19.gu-en.gu",
      "hi": "wmt14.hi-en.hi",
      "iu": "wmt20.iu-en.iu",
      "ja": "wmt20.ja-en.ja",
      "kk": "wmt19.kk-en.kk",
      "km": "wmt20.km-en.km",
      "lt": "wmt19.lt-en.lt",
      "lv": "wmt17.lv-en.lv",
      "pl": "wmt20.pl-en.pl",
      "ps": "wmt20.ps-en.ps",
      "ro": "wmt16.ro-en.ro",
      "ru": "wmt20.ru-en.ru",
      "ta": "wmt20.ta-en.ta",
      "tr": "wmt18.tr-en.tr",
      "zh": "wmt20.zh-en.zh",
  }

  for lang_code, dataset_name in tqdm(ERSATZ_TEST_DATASETS.items(), desc="ersatz"):
      ds = [
          preprocess_sentence(line)
          for line in open(os.path.join(ersatz_path, lang_code, dataset_name))
      ]
      results[lang_code]["ersatz"].update(ds)

  ud_configs = [
      "af_afribooms",
      "akk_pisandub",
      "akk_riao",
      "aqz_tudet",
      "sq_tsa",
      "am_att",
      "grc_perseus",
      "grc_proiel",
      "apu_ufpa",
      "ar_nyuad",
      "ar_padt",
      "ar_pud",
      "hy_armtdp",
      "aii_as",
      "bm_crb",
      "eu_bdt",
      "be_hse",
      "bho_bhtb",
      "br_keb",
      "bg_btb",
      "bxr_bdt",
      "yue_hk",
      "ca_ancora",
      "zh_cfl",
      "zh_gsd",
      "zh_gsdsimp",
      "zh_hk",
      "zh_pud",
      "ckt_hse",
      "lzh_kyoto",
      "cop_scriptorium",
      "hr_set",
      "cs_cac",
      "cs_cltt",
      "cs_fictree",
      "cs_pdt",
      "cs_pud",
      "da_ddt",
      "nl_alpino",
      "nl_lassysmall",
      "en_esl",
      "en_ewt",
      "en_gum",
      "en_gumreddit",
      "en_lines",
      "en_partut",
      "en_pronouns",
      "en_pud",
      "myv_jr",
      "et_edt",
      "et_ewt",
      "fo_farpahc",
      "fo_oft",
      "fi_ftb",
      "fi_ood",
      "fi_pud",
      "fi_tdt",
      "fr_fqb",
      "fr_ftb",
      "fr_gsd",
      "fr_partut",
      "fr_pud",
      "fr_sequoia",
      "fr_spoken",
      "gl_ctg",
      "gl_treegal",
      "de_gsd",
      "de_hdt",
      "de_lit",
      "de_pud",
      "got_proiel",
      "el_gdt",
      "he_htb",
      "qhe_hiencs",
      "hi_hdtb",
      "hi_pud",
      "hu_szeged",
      "is_icepahc",
      "is_pud",
      "id_csui",
      "id_gsd",
      "id_pud",
      "ga_idt",
      "it_isdt",
      "it_partut",
      "it_postwita",
      "it_pud",
      "it_twittiro",
      "it_vit",
      "ja_bccwj",
      "ja_gsd",
      "ja_modern",
      "ja_pud",
      "krl_kkpp",
      "kk_ktb",
      "kfm_aha",
      "koi_uh",
      "kpv_ikdp",
      "kpv_lattice",
      "ko_gsd",
      "ko_kaist",
      "ko_pud",
      "kmr_mg",
      "la_ittb",
      "la_llct",
      "la_perseus",
      "la_proiel",
      "lv_lvtb",
      "lt_alksnis",
      "lt_hse",
      "olo_kkpp",
      "mt_mudt",
      "gv_cadhan",
      "mr_ufal",
      "gun_dooley",
      "gun_thomas",
      "mdf_jr",
      "myu_tudet",
      "pcm_nsc",
      "nyq_aha",
      "sme_giella",
      "no_bokmaal",
      "no_nynorsk",
      "no_nynorsklia",
      "cu_proiel",
      "fro_srcmf",
      "orv_rnc",
      "orv_torot",
      "otk_tonqq",
      "fa_perdt",
      "fa_seraji",
      "pl_lfg",
      "pl_pdb",
      "pl_pud",
      "pt_bosque",
      "pt_gsd",
      "pt_pud",
      "ro_nonstandard",
      "ro_rrt",
      "ro_simonero",
      "ru_gsd",
      "ru_pud",
      "ru_syntagrus",
      "ru_taiga",
      "sa_ufal",
      "sa_vedic",
      "gd_arcosg",
      "sr_set",
      "sms_giellagas",
      "sk_snk",
      "sl_ssj",
      "sl_sst",
      "soj_aha",
      "ajp_madar",
      "es_ancora",
      "es_gsd",
      "es_pud",
      "swl_sslc",
      "sv_lines",
      "sv_pud",
      "sv_talbanken",
      "gsw_uzh",
      "tl_trg",
      "tl_ugnayan",
      "ta_mwtt",
      "ta_ttb",
      "te_mtg",
      "th_pud",
      "tpn_tudet",
      "qtd_sagt",
      "tr_boun",
      "tr_gb",
      "tr_imst",
      "tr_pud",
      "uk_iu",
      "hsb_ufal",
      "ur_udtb",
      "ug_udt",
      "vi_vtb",
      "wbp_ufal",
      "cy_ccg",
      "wo_wtb",
      "yo_ytb",
  ]
  for config in tqdm(ud_configs, desc="ud"):
      try:
          lang_code, _ = config.split("_")
          ud_sentences = _load_ud_sentences_from_github(config)
      except Exception as e:
          print(f"Error loading dataset for {config}: {e}")
          continue
      results[lang_code]["ud"].update(ud_sentences)

  with open("results.json", "w") as f:
      # convert set to list
      results = {
          lang_code: {
              dataset_name: list(results[lang_code][dataset_name])
              for dataset_name in results[lang_code]
          }
          for lang_code in results
      }
      json.dump(results, f)
  return results


def tokenize_text(text: str) -> list[str]:
  model_handle = _get_sbd_model_handle()
  if model_handle is None:
      sentences, offsets = text_to_sentences_and_offsets(text)
      results = []
      last_start = None
      last_sentence = None
      for sentence, (start, end) in zip(sentences.split("\n"), offsets):
          # this is to include trailing whitespaces
          if last_start is not None and last_sentence is not None:
              results.append(text[last_start:start])
          last_start = start
          last_sentence = sentence
      results.append(text[last_start:])
      assert len(text) == len("".join(results))
      return results

  raw_sentences = [s for s in text_to_sentences_with_model(model_handle, text).split("\n") if s]
  if not raw_sentences:
      return [text]

  starts: list[int] = []
  cursor = 0 
  for sentence in raw_sentences:
      start = text.find(sentence, cursor)
      if start == -1:
          start = cursor
      starts.append(start)
      cursor = start + len(sentence)

  results = []
  for i, start in enumerate(starts):
      end = starts[i + 1] if i + 1 < len(starts) else len(text)
      results.append(text[start:end])
  return results


def basic_tokenize_text(text: str) -> list[str]:
  results = []
  last_start = None
  last_sentence = None
  for sentence, start, end in split_sentences(
      text, min_sentence_len=1, retain_format=True
  ):
      start += len(sentence) - len(sentence.lstrip(" "))
      if last_start is not None and last_sentence is not None:
          results.append(text[last_start:start])
      last_start = start
      last_sentence = sentence
  results.append(text[last_start:])
  return results


def sat_tokenize_text(text: str) -> list[str]:
  model = _get_sat_model()
  sentences = model.split(text)

  # Handle generators and nested lists returned by wtpsplit.
  if not isinstance(sentences, list):
      sentences = list(sentences)
  if sentences and isinstance(sentences[0], list):
      flattened: list[str] = []
      for sentence_list in sentences:
          flattened.extend(sentence_list)
      sentences = flattened

  # Keep non-empty outputs only.
  return [str(sentence) for sentence in sentences if str(sentence)]


def evaluate_lang(
  lang_code: str,
  datasets: dict[str, dict[str, set[str]]],
  method: Callable[[str], list[str]],
  name: str,
):
  sentences = list(itertools.chain.from_iterable(datasets[lang_code].values()))
  metrics = []
  text = Constants.SEPARATORS[lang_code].join(sentences)
  doc_metrics = {}
  predicted = method(text)
  doc_metrics = evaluate_sentences(
      lang_code,
      sentences,
      predicted,
      return_indices=True,
  )
  f1 = doc_metrics[0]
  doc_metrics = doc_metrics[1]
  metrics.append(doc_metrics)

  return {
      "lang_code": lang_code,
      "f1": f1 * 100,
      "precision": doc_metrics["precision"] * 100,
      "recall": doc_metrics["recall"] * 100,
      "length": doc_metrics["length"],
      "name": name,
  }


def compare_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
  results: list[dict[str, Any]] = []

  def get_best_value(key: str) -> float | None:
      values = [record[key] for record in records]
      best_value = max(values)
      return best_value if values.count(best_value) == 1 else None

  best_f1 = get_best_value("f1")
  best_precision = get_best_value("precision")
  best_recall = get_best_value("recall")

  for record in records:
      results.append(
          {
              "name": f"**{record['name']}**"
              if record["f1"] == best_f1
              else record["name"],
              "lang_code": record["lang_code"],
              "f1": f"**{record['f1']:.2f}**"
              if record["f1"] == best_f1
              else f"{record['f1']:.2f}",
              "precision": f"**{record['precision']:.2f}**"
              if record["precision"] == best_precision
              else f"{record['precision']:.2f}",
              "recall": f"**{record['recall']:.2f}**"
              if record["recall"] == best_recall
              else f"{record['recall']:.2f}",
              "length": record["length"],
          }
      )
  return results


if __name__ == "__main__":
  import atexit
  import typer

  def main(
      ersatz_path: str = typer.Option(
          "/Users/chenghao/Downloads/ersatz-test-suite-main/segmented",
          help="Path to the ersatz test suite",
      ),
  ):
      print("Loading datasets...")
      datasets = load_datasets(ersatz_path)
      records: list[dict[str, Any]] = []
      raw_records: list[dict[str, Any]] = []
      methods = [
          (basic_tokenize_text, "basic"),
          (tokenize_text, "blingfire"),
          (sat_tokenize_text, "sat-3l-sm"),
      ]

      print("Running benchmark...")
      for lang_code in tqdm(sorted(datasets.keys()), desc="benchmark", unit="lang"):
          current_records = []
          for method, name in tqdm(
              methods,
              desc=f"{lang_code} methods",
              unit="model",
              leave=False,
          ):
              current_records.append(evaluate_lang(lang_code, datasets, method, name))
          records.extend(compare_records(current_records))
          raw_records.extend(current_records)
      df = pd.DataFrame(records)
      df = df.sort_values(by="length", ascending=False)
      df.to_markdown(sys.stdout, index=False)

      # compare averages
      raw_df = pd.DataFrame(raw_records)
      raw_df = raw_df.sort_values(by="length", ascending=False)
      print(raw_df[raw_df["name"] == "basic"][["f1", "precision", "recall"]].mean())
      print(
          raw_df[raw_df["name"] == "blingfire"][["f1", "precision", "recall"]].mean()
      )

  atexit.register(_free_sbd_model_handle)
  typer.run(main)
