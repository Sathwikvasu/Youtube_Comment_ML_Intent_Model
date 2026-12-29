import pandas as pd
import os
import glob

def process_datasets(raw_dir, output_path, max_per_category=40000):
    print("Loading datasets...")
    all_dfs = []

    # 1. Load the large sentiment dataset (train_data1.csv)
    try:
        df_large_sentiment = pd.read_csv(os.path.join(raw_dir, 'train_data1.csv'))
        df_large_sentiment = df_large_sentiment.rename(columns={'CommentText': 'text', 'Sentiment': 'intent'})
        df_large_sentiment = df_large_sentiment[['text', 'intent']].dropna()
        df_large_sentiment['intent'] = df_large_sentiment['intent'].str.lower().str.strip()
        all_dfs.append(df_large_sentiment)
        print(f"Loaded large sentiment dataset: {len(df_large_sentiment)} rows")
    except Exception as e:
        print(f"Error loading large sentiment dataset: {e}")

    # 2. YoutubeCommentsDataSet.csv (Additional Sentiment)
    try:
        df_sentiment = pd.read_csv(os.path.join(raw_dir, 'YoutubeCommentsDataSet.csv'))
        df_sentiment = df_sentiment.rename(columns={'Comment': 'text', 'Sentiment': 'intent'})
        df_sentiment = df_sentiment[['text', 'intent']].dropna()
        df_sentiment['intent'] = df_sentiment['intent'].str.lower().str.strip()
        all_dfs.append(df_sentiment)
        print(f"Loaded additional sentiment dataset: {len(df_sentiment)} rows")
    except Exception as e:
        print(f"Error loading additional sentiment dataset: {e}")

    # 3. youtoxic_english_1000.csv (Toxicity)
    try:
        df_toxic = pd.read_csv(os.path.join(raw_dir, 'youtoxic_english_1000.csv'))
        df_toxic_formatted = pd.DataFrame({
            'text': df_toxic['Text'],
            'intent': df_toxic[[c for c in df_toxic.columns if c.startswith('Is')]].any(axis=1).apply(lambda x: 'toxic' if x else 'neutral')
        })
        all_dfs.append(df_toxic_formatted.dropna())
        print(f"Loaded Toxic dataset: {len(df_toxic_formatted)} rows")
    except Exception as e:
        print(f"Error loading Toxic dataset: {e}")

    # 4. youtube0*_*.csv (Spam)
    spam_files = glob.glob(os.path.join(raw_dir, 'youtube0*.csv'))
    if spam_files:
        df_spam_list = []
        for sf in spam_files:
            try:
                df_s = pd.read_csv(sf)
                df_s_formatted = pd.DataFrame({
                    'text': df_s['content'],
                    'intent': df_s['class'].apply(lambda x: 'spam' if str(x).lower() in ['true', '1'] else 'neutral')
                })
                df_spam_list.append(df_s_formatted)
            except Exception as e:
                print(f"Error loading {sf}: {e}")
        
        if df_spam_list:
            df_spam_all = pd.concat(df_spam_list)
            all_dfs.append(df_spam_all.dropna())
            print(f"Loaded Spam datasets: {len(df_spam_all)} rows")

    # 5. toxic_dataset.csv (Additional Toxicity)
    try:
        df_toxic_additional = pd.read_csv(os.path.join(raw_dir, 'toxic_dataset.csv'))
        df_toxic_additional_formatted = pd.DataFrame({
            'text': df_toxic_additional['tweet'],
            'intent': df_toxic_additional['Toxicity'].apply(lambda x: 'toxic' if x == 1 else 'neutral')
        })
        all_dfs.append(df_toxic_additional_formatted.dropna())
        print(f"Loaded additional toxic dataset: {len(df_toxic_additional_formatted)} rows")
    except Exception as e:
        print(f"Error loading additional toxic dataset: {e}")

    if all_dfs:
        print("\nCombining all datasets...")
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=['text'])
        
        print(f"Total unique rows before balancing: {len(combined_df)}")
        print("Original distribution:")
        print(combined_df['intent'].value_counts())

        print(f"\nBalancing dataset: Capping each category at {max_per_category} samples...")
        
        balanced_dfs = []
        for intent in combined_df['intent'].unique():
            intent_df = combined_df[combined_df['intent'] == intent]
            if len(intent_df) > max_per_category:
                balanced_dfs.append(intent_df.sample(max_per_category, random_state=42))
            else:
                balanced_dfs.append(intent_df)
        
        unified_df = pd.concat(balanced_dfs, ignore_index=True)
        
        # Shuffle the final balanced dataset
        unified_df = unified_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        unified_df.to_csv(output_path, index=False)
        
        print(f"\nSuccessfully saved balanced and unified dataset to {output_path} ({len(unified_df)} rows)")
        print("\nFinal Intent Distribution:")
        print(unified_df['intent'].value_counts())
    else:
        print("No datasets were successfully loaded.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    output_path = os.path.join(base_dir, 'data', 'processed', 'unified_dataset.csv')
    process_datasets(raw_dir, output_path)
