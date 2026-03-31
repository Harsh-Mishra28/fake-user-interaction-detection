import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # --------------------------------
    # Required base columns
    # --------------------------------

    base_columns = [
        "followers",
        "following",
        "posts_count",
        "account_age_days",
        "views",
        "likes",
        "comments",
        "shares",
        "saves",
        "story_views"
    ]

    # Create missing columns automatically
    for col in base_columns:
        if col not in df.columns:
            df[col] = 0

    # Fill NaN values
    df[base_columns] = df[base_columns].fillna(0)

    # --------------------------------
    # Avoid division by zero
    # --------------------------------

    df["views"] = df["views"].replace(0, 1)
    df["followers"] = df["followers"].replace(0, 1)
    df["following"] = df["following"].replace(0, 1)
    df["posts_count"] = df["posts_count"].replace(0, 1)
    df["account_age_days"] = df["account_age_days"].replace(0, 1)

    # --------------------------------
    # Core engagement metrics
    # --------------------------------

    df["engagement_rate"] = (
        df["likes"] +
        df["comments"] +
        df["shares"] +
        df["saves"]
    ) / df["views"]

    df["follower_engagement_ratio"] = (
        df["likes"] +
        df["comments"]
    ) / df["followers"]

    df["follow_ratio"] = df["followers"] / df["following"]

    # --------------------------------
    # Interaction metrics
    # --------------------------------

    df["comment_rate"] = df["comments"] / df["views"]

    df["share_rate"] = df["shares"] / df["views"]

    df["save_rate"] = df["saves"] / df["views"]

    df["story_view_ratio"] = df["story_views"] / df["followers"]

    # --------------------------------
    # Activity metrics
    # --------------------------------

    df["post_frequency"] = df["posts_count"] / df["account_age_days"]

    df["engagement_per_post"] = (
        df["likes"] +
        df["comments"] +
        df["shares"]
    ) / df["posts_count"]

    # Audience reach
    df["audience_reach_ratio"] = df["views"] / df["followers"]

    # --------------------------------
    # Advanced behavioral metrics
    # --------------------------------

    df["engagement_consistency"] = (
        df["likes"] +
        df["comments"] +
        df["shares"]
    ) / df["followers"]

    df["virality_score"] = (
        df["shares"] +
        df["comments"]
    ) / df["views"]

    return df