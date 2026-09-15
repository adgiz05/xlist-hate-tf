import io
import os
import sys
import shutil
import zipfile

import requests
import datasets
import polars as pl

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import DATA_ROOT


class DatasetDownloader:
    """Downloads the five benchmarks into `runs/data/`, one directory each.

    Every corpus is reduced to the same three columns, `example_id`, `text` and
    a binary `label`, so that the rest of the pipeline does not need to know
    which benchmark it is reading.
    """
    __DATA_PATH = DATA_ROOT

    @classmethod
    def download_measuring_hate_speech(cls):
        ds = datasets.load_dataset("ucberkeley-dlab/measuring-hate-speech")

        # Step 1. Change to Polars DataFrame for faster processing
        df = ds["train"].to_polars()

        # Step 2. Map hate_speech_score: (>0.5 -> 1), (<=0.5 -> 0)
        df = df.with_columns(
            pl.when(pl.col("hate_speech_score") > 0.5)
              .then(1)
              .otherwise(0)
              .alias("hate_speech_label")
        )

        # Step 3. Group by comment_id and aggregate labels
        df = df.group_by("comment_id").agg([
            pl.first("text").alias("text"),
            pl.col("hate_speech_label").mode().first().alias("label")
        ])

        # Step 4. Rename comment_id to example_id
        df = df.rename({"comment_id": "example_id"})

        # Step 5. Convert back to Dataset
        ds = datasets.Dataset.from_polars(df)

        # Step 6. Shuffle and split into train/validation/test sets
        ds = ds.shuffle(seed=42)
        train_testvalid = ds.train_test_split(test_size=0.2, seed=42)
        test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)
        ds = datasets.DatasetDict({
            'train': train_testvalid['train'],
            'validation': test_valid['train'],
            'test': test_valid['test']
        })

        # Step 7. Save to disk
        ds.save_to_disk(os.path.join(cls.__DATA_PATH, "measuring_hate_speech"))

    @classmethod
    def download_ethos(cls):
        # Step 1: Open the CSV file directly from the URL with polars
        df = pl.read_csv(
            "https://raw.githubusercontent.com/intelligence-csd-auth-gr/Ethos-Hate-Speech-Dataset"
            "/master/ethos/ethos_data/Ethos_Dataset_Binary.csv",
            separator=";",
        )

        # Step 2: Rename columns and make label column an integer
        df = df.rename({ "comment": "text", "isHate": "label", })
        df = df.with_columns(
            pl.when(pl.col("label") >= 0.5)
              .then(1)
              .otherwise(0)
              .cast(pl.Int32)
              .alias("label")
        )

        # Step 3: Add example_id column
        df = df.with_columns(pl.arange(0, df.height).alias("example_id"))
        
        # Step 4: Create a Dataset from Polars DataFrame
        ds = datasets.DatasetDict({'test': datasets.Dataset.from_polars(df)})

        # Step 5: Save to disk
        ds.save_to_disk(os.path.join(cls.__DATA_PATH, "ethos"))

    @classmethod
    def download_hatexplain(cls):
        URL = "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/dataset.json"

        # Step 1: Download file
        request = requests.get(URL)
        data = request.json()

        # Step 2: Parse data
        parsed_data = []
        for _, item in data.items():
            labels = [a["label"] for a in item["annotators"]]
            entry = {
                "example_id": item["post_id"],
                "text": " ".join(item["post_tokens"]),
                "label": int(max(set(labels), key=labels.count) == "hatespeech"),
            }
            parsed_data.append(entry)

        # Step 3: Create Dataset, shuffle and split the data
        ds = datasets.Dataset.from_list(parsed_data)
        ds = ds.shuffle(seed=42)
        train_testvalid = ds.train_test_split(test_size=0.2, seed=42)
        test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)
        ds = datasets.DatasetDict({
            'train': train_testvalid['train'],
            'validation': test_valid['train'],
            'test': test_valid['test']
        })

        # Step 4: Save to disk
        ds.save_to_disk(os.path.join(cls.__DATA_PATH, "hatexplain"))

    @classmethod
    def download_stormfront(cls):
        DATA_PATH = cls.__DATA_PATH + "stormfront/"
        
        GITHUB_REPO = "Vicomtech/hate-speech-dataset"
        BRANCH = "master"

        # Step 1. Download entire repo as zip
        zip_url = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/{BRANCH}.zip"
        print("Downloading repository as zip...")
        response = requests.get(zip_url)
        response.raise_for_status()

        # Step 2. Extract zip in memory
        print("Extracting files...")
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(DATA_PATH + "tmp/")

        # Step 3. Find the extracted folder (GitHub adds repo name + branch to the folder)
        repo_name = GITHUB_REPO.split('/')[-1]
        extracted_folder = f"{DATA_PATH}tmp/{repo_name}-{BRANCH}"

        # Step 4. Download annotations metadata
        metadata_path = f"{extracted_folder}/annotations_metadata.csv"
        metadata_df = pl.read_csv(metadata_path)

        # Step 5. Download all text files and create dataset
        data = []
        for idx, row in enumerate(metadata_df.iter_rows()):
            file_id, *_, label = row
            
            # Read the text file from extracted folder
            file_path = f"{extracted_folder}/all_files/{file_id}.txt"
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                    
            data.append({
                'text': text,
                'label': int(label == "hate"),
                'example_id': idx,
            })

        # Step 6. Create HuggingFace dataset, shuffle and split
        ds = datasets.Dataset.from_list(data)
        ds = ds.shuffle(seed=42)
        train_testvalid = ds.train_test_split(test_size=0.2, seed=42)
        test_valid = train_testvalid['test'].train_test_split(test_size=0.5, seed=42)
        ds = datasets.DatasetDict({
            'train': train_testvalid['train'],
            'validation': test_valid['train'],
            'test': test_valid['test']
        })

        # Step 7. Remove temporary extracted files and save dataset
        shutil.rmtree(DATA_PATH + "tmp/")
        ds.save_to_disk(os.path.join(cls.__DATA_PATH, "stormfront"))

    @classmethod
    def download_hatecheck(cls):
        ds = datasets.load_dataset("Paul/hatecheck")
        
        # Step 1. Rename column test_case -> text
        ds = ds.rename_column("test_case", "text")

        # Step 2. Map label_gold to label (0: non-hateful, 1: hateful)
        ds = ds.map(lambda x: {"label": 1 if x["label_gold"] == "hateful" else 0})
        ds = ds.remove_columns("label_gold")

        # Step 3. Add example_id column
        ds = ds.map(lambda x, idx: {"example_id": idx}, with_indices=True)
        
        # Step 4. Remove all columns except text, label, example_id
        cols_to_remove = [
            col for col in ds['test'].column_names
            if col not in ["text", "label", "example_id"]
        ]
        ds = ds.remove_columns(cols_to_remove)

        # Step 5. Save to disk
        ds.save_to_disk(os.path.join(cls.__DATA_PATH, "hatecheck"))
        


if __name__ == "__main__":
    DatasetDownloader.download_measuring_hate_speech()
    DatasetDownloader.download_ethos()
    DatasetDownloader.download_hatexplain()
    DatasetDownloader.download_stormfront()
    DatasetDownloader.download_hatecheck()
