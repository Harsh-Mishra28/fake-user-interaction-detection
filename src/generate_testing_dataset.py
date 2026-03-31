import pandas as pd
import numpy as np
import os

def generate_testing_dataset():
    np.random.seed(999) # Different seed from training
    num_samples = 500
    data = []
    
    # Variety of accounts
    types = np.random.choice(['genuine', 'suspicious', 'viral'], size=num_samples, p=[0.6, 0.3, 0.1])

    for t in types:
        if t == 'genuine':
            account_age_days = np.random.randint(30, 1500)
            posts_count = np.random.randint(10, 500)
            followers = np.random.randint(100, 5000)
            following = np.random.randint(50, 1000)
            views = followers * np.random.uniform(0.1, 0.8)
            likes = views * np.random.uniform(0.05, 0.15)
            comments = views * np.random.uniform(0.005, 0.05)
            shares = views * np.random.uniform(0.001, 0.02)
            saves = views * np.random.uniform(0.01, 0.05)
            story_views = followers * np.random.uniform(0.1, 0.3)
        elif t == 'suspicious':
            account_age_days = np.random.randint(1, 100)
            posts_count = np.random.choice([np.random.randint(0, 5), np.random.randint(500, 2000)]) 
            followers = np.random.randint(0, 100)
            following = np.random.randint(1000, 5000)
            if np.random.rand() > 0.5:
                views = followers * np.random.uniform(0.01, 0.1)
                likes = np.random.randint(0, 5)
                comments = 0
                shares = 0
                saves = 0
                story_views = np.random.randint(0, 10)
            else:
                views = followers * np.random.uniform(5, 20) 
                likes = views * np.random.uniform(0.5, 0.9) 
                comments = np.random.randint(0, 2) 
                shares = 0
                saves = 0
                story_views = 0
        elif t == 'viral':
            account_age_days = np.random.randint(100, 2000)
            posts_count = np.random.randint(50, 1000)
            followers = np.random.randint(10000, 1000000)
            following = np.random.randint(10, 500) 
            views = followers * np.random.uniform(0.5, 3.0) 
            likes = views * np.random.uniform(0.1, 0.3)
            comments = views * np.random.uniform(0.02, 0.1)
            shares = views * np.random.uniform(0.05, 0.2)
            saves = views * np.random.uniform(0.05, 0.15)
            story_views = followers * np.random.uniform(0.2, 0.5)
            
        row = {
            'followers': int(followers),
            'following': int(following),
            'posts_count': int(posts_count),
            'account_age_days': int(account_age_days),
            'views': int(views),
            'likes': int(likes),
            'comments': int(comments),
            'shares': int(shares),
            'saves': int(saves),
            'story_views': int(story_views)
        }
        data.append(row)
        
    df = pd.DataFrame(data)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].clip(lower=0)
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/testing_dataset.csv', index=False)
    print("Testing dataset created successfully at 'data/testing_dataset.csv'.")

if __name__ == "__main__":
    generate_testing_dataset()
