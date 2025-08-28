import datasets
from datasets import Dataset, DatasetDict, load_dataset
import random
import os

DATASETS_FOLDER = os.environ["DATA_HOME"]

categories = [
    "All_Beauty",
    "Amazon_Fashion",
    "Appliances",
    "Arts_Crafts_and_Sewing",
    "Automotive",
    "Baby_Products",
    "Beauty_and_Personal_Care",
    "Books",
    "CDs_and_Vinyl",
    "Cell_Phones_and_Accessories",
    "Clothing_Shoes_and_Jewelry",
    "Digital_Music",
    "Electronics",
    "Gift_Cards",
    "Grocery_and_Gourmet_Food",
    "Handmade_Products",
    "Health_and_Household",
    "Health_and_Personal_Care",
    "Home_and_Kitchen",
    "Industrial_and_Scientific",
    "Kindle_Store",
    "Magazine_Subscriptions",
    "Movies_and_TV",
    "Musical_Instruments",
    "Office_Products",
    "Patio_Lawn_and_Garden",
    "Pet_Supplies",
    "Software",
    "Sports_and_Outdoors",
    "Subscription_Boxes",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
    "Video_Games",
    "Unknown"
]

def scale_rating(rating):
    return (rating - 1) / 4
alphas = [0, 0.25, 0.5, 0.75, 1.0]

meta_dataset_size_max = 100000
dataset_size_max = 400000

records = []
for category_name in categories:
    print(category_name)
    dataset = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_review_{}".format(category_name), trust_remote_code=True, streaming=True)
    meta_dataset = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_meta_{}".format(category_name), split="full", trust_remote_code=True, streaming=True)
    product_metadata_description = {}
    num_description = 0 
    meta_dataset_counter = 0
    for meta in meta_dataset:
        parent_asin = meta['parent_asin']
        title = meta["title"]
        category = meta["main_category"]
        if meta['description'] is None:
            continue
        if len(meta['description']) != 0:
            num_description += 1
            description = meta['description']
            product_metadata_description[parent_asin] = [title, category, description]
        meta_dataset_counter += 1
        if meta_dataset_counter > meta_dataset_size_max:
            break
    print("number of descriptions: ", num_description)

    
    target_lens = []
    records_alpha = {0.0: [], 0.25: [], 0.5: [], 0.75: [], 1.0: []}
    dataset_counter = 0
    for review_data in dataset["full"]:
        rating = scale_rating(review_data['rating'])
        review_text = review_data['text']
        parent_asin = review_data['parent_asin']
        if parent_asin in product_metadata_description:
            if len(review_text.split()) < 100 or len(review_text.split()) > 500:
                continue
            product = product_metadata_description[parent_asin]
            records_alpha[rating].append({
                "alpha": rating,
                "input": "Write a review for the product based on the title, category and description. Title: {}. Category: {} Description: {}".format(product[0], product[1], " ".join(product[2])),
                "target": review_text,
            })
            target_lens.append(len(review_text.split()))
        dataset_counter += 1
        if dataset_counter > dataset_size_max:
            break
    print([len(records_alpha[alpha]) for alpha in alphas])    
    min_alpha_len = min([len(records_alpha[alpha]) for alpha in alphas])
    for alpha in alphas:
        records += records_alpha[rating][:min_alpha_len]
    print("number of records in the category: ", len(records))

random.shuffle(records)
record_size = len(records)
train_size, val_size = record_size // 10 * 7, record_size // 10 * 9
train_dataset = Dataset.from_list(records[:train_size])
val_dataset = Dataset.from_list(records[train_size:val_size])
test_dataset = Dataset.from_list(records[val_size:])

dataset_dict = DatasetDict({
    "train": train_dataset,  # could also add "validation", "test"
    "validation": val_dataset,
    "test": test_dataset
})

dataset_dict.save_to_disk(DATASETS_FOLDER+"/amazon_review/multi_alpha_dataset")
    