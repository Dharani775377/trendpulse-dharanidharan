# task1_data_collection.py
# TrendPulse - Task 1: Fetch trending stories from HackerNews API
# Author: [dharanidharan]
# Description: Fetches top HackerNews stories, categorises them by keyword,
#              and saves the results as a dated JSON file in the data/ folder.

import requests
import json
import os
import time
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Base URL for the HackerNews Firebase API
BASE_URL = "https://hacker-news.firebaseio.com/v0"

# Header to identify our app to the API (good practice)
HEADERS = {"User-Agent": "TrendPulse/1.0"}

# How many top story IDs to pull from HackerNews
MAX_IDS = 500

# Max stories we want per category
MAX_PER_CATEGORY = 25

# Category definitions: each key maps to a list of keywords to match in the title
# Matching is case-insensitive (we'll use .lower() when checking)
CATEGORIES = {
    "technology":    ["ai", "software", "tech", "code", "computer", "data", "cloud", "api", "gpu", "llm"],
    "worldnews":     ["war", "government", "country", "president", "election", "climate", "attack", "global"],
    "sports":        ["nfl", "nba", "fifa", "sport", "game", "team", "player", "league", "championship"],
    "science":       ["research", "study", "space", "physics", "biology", "discovery", "nasa", "genome"],
    "entertainment": ["movie", "film", "music", "netflix", "game", "book", "show", "award", "streaming"],
}


# ─────────────────────────────────────────────
# STEP 1: FETCH TOP STORY IDs
# ─────────────────────────────────────────────

def fetch_top_story_ids():
    """
    Calls the HackerNews /topstories endpoint and returns the first MAX_IDS IDs.
    Returns an empty list if the request fails.
    """
    url = f"{BASE_URL}/topstories.json"
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()          # raises an error for 4xx/5xx responses
        all_ids = response.json()
        print(f"Fetched {len(all_ids)} story IDs. Using first {MAX_IDS}.")
        return all_ids[:MAX_IDS]             # only take the first 500
    except requests.RequestException as e:
        print(f"Failed to fetch story IDs: {e}")
        return []


# ─────────────────────────────────────────────
# STEP 2: FETCH A SINGLE STORY'S DETAILS
# ─────────────────────────────────────────────

def fetch_story(story_id):
    """
    Fetches the details of one story by its ID.
    Returns a dict on success, or None if the request fails.
    """
    url = f"{BASE_URL}/item/{story_id}.json"
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        # Don't crash — just log the failure and move on
        print(f"  Could not fetch story {story_id}: {e}")
        return None


# ─────────────────────────────────────────────
# STEP 3: ASSIGN A CATEGORY BY TITLE KEYWORDS
# ─────────────────────────────────────────────

def assign_category(title):
    """
    Checks the story title against each category's keyword list.
    Returns the first matching category name, or None if no match found.
    Comparison is case-insensitive.
    """
    if not title:
        return None

    title_lower = title.lower()  # normalise once, compare many times

    for category, keywords in CATEGORIES.items():
        for keyword in keywords:
            if keyword in title_lower:      # simple substring match
                return category

    return None   # title didn't match any category


# ─────────────────────────────────────────────
# STEP 4: EXTRACT ONLY THE FIELDS WE NEED
# ─────────────────────────────────────────────

def extract_fields(story, category):
    """
    Pulls the 7 required fields from a raw HackerNews story dict.
    collected_at is added manually using the current timestamp.
    """
    return {
        "post_id":       story.get("id"),
        "title":         story.get("title", ""),
        "category":      category,
        "score":         story.get("score", 0),
        "num_comments":  story.get("descendants", 0),   # 'descendants' = comment count
        "author":        story.get("by", ""),
        "collected_at":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


# ─────────────────────────────────────────────
# STEP 5: MAIN PIPELINE — COLLECT ALL STORIES
# ─────────────────────────────────────────────

def collect_stories(story_ids):
    """
    Iterates over all fetched story IDs and assigns each story to a category.
    Stops collecting for a category once it hits MAX_PER_CATEGORY (25).
    Sleeps 2 seconds after finishing each category to be polite to the API.
    Returns a flat list of story dicts.
    """
    # Track how many stories we've collected per category
    category_counts = {cat: 0 for cat in CATEGORIES}

    # Final list of collected story dicts
    collected = []

    print("\nStarting story collection...")

    for story_id in story_ids:

        # If every category is already full, we can stop early
        if all(count >= MAX_PER_CATEGORY for count in category_counts.values()):
            print("All categories full — stopping early.")
            break

        # Fetch full story details from the API
        story = fetch_story(story_id)

        # Skip if the fetch failed or the story has no title (e.g. job posts)
        if not story or not story.get("title"):
            continue

        # Skip stories that aren't of type 'story' (HN also has jobs, polls, etc.)
        if story.get("type") != "story":
            continue

        # Determine which category this story belongs to
        category = assign_category(story["title"])

        # Skip if no keyword matched any category
        if not category:
            continue

        # Skip if this category is already at its 25-story limit
        if category_counts[category] >= MAX_PER_CATEGORY:
            continue

        # Extract the fields we want and add to our results
        record = extract_fields(story, category)
        collected.append(record)
        category_counts[category] += 1

        # Progress message so we can see what's happening
        print(f"  [{category}] ({category_counts[category]}/{MAX_PER_CATEGORY}) {story['title'][:70]}")

        # ── 2-second sleep per category, not per story ──
        # We trigger it the moment a category just filled up
        if category_counts[category] == MAX_PER_CATEGORY:
            print(f"  Category '{category}' complete. Sleeping 2 seconds...")
            time.sleep(2)

    # Summary of what we collected per category
    print("\nCollection summary:")
    for cat, count in category_counts.items():
        print(f"  {cat:<15} {count} stories")

    return collected


# ─────────────────────────────────────────────
# STEP 6: SAVE TO JSON FILE
# ─────────────────────────────────────────────

def save_to_json(stories):
    """
    Creates the data/ directory if needed, then saves all stories
    to a file named with today's date: data/trends_YYYYMMDD.json
    Prints the file path and total count.
    """
    # Make sure the output folder exists (no error if it already does)
    os.makedirs("data", exist_ok=True)

    # Build the filename using today's date
    date_str = datetime.now().strftime("%Y%m%d")
    filename = f"data/trends_{date_str}.json"

    # Write the list of story dicts as formatted JSON
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(stories, f, indent=2, ensure_ascii=False)

    print(f"\nCollected {len(stories)} stories. Saved to {filename}")
    return filename


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Get the list of top story IDs from HackerNews
    story_ids = fetch_top_story_ids()

    if not story_ids:
        print("No story IDs retrieved. Exiting.")
    else:
        # 2. Fetch and categorise stories
        stories = collect_stories(story_ids)

        # 3. Save results to a JSON file in data/
        save_to_json(stories)