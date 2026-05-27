import os
from dotenv import load_dotenv
import time
import pandas as pd
from atproto import Client

load_dotenv()

BLUESKY_HANDLE = os.getenv('BLUESKY_HANDLE')
BLUESKY_APP_PASSWORD = os.getenv('BLUESKY_APP_PASSWORD')

def scrape_general_bluesky_posts(total_target=10000, chunk_size=1000):
    print(f"\n--- Starting General Scrape (Target: {total_target} posts) ---")

    try:
        client = Client()
        client.login(BLUESKY_HANDLE, BLUESKY_APP_PASSWORD)
    except Exception as e:
        print(f"Failed to log in. Check your credentials: {e}")
        return

    # Top 10 most common English words. Almost every post has one of these.
    stop_words = ["the", "and", "to", "of", "a", "in", "is", "it", "you", "that"]

    collected_data = []
    total_collected = 0
    part_num = 1

    for word in stop_words:
        if total_collected >= total_target:
            break

        print(f"\nFetching general posts containing: '{word}'...")
        cursor = None

        while total_collected < total_target:
            try:
                # Fetch up to 100 posts at a time
                response = client.app.bsky.feed.search_posts(
                    {'q': word, 'limit': 100, 'cursor': cursor}
                )

                for post in response.posts:
                    clean_text = post.record.text.strip()

                    # Filter out purely spam/empty posts (require at least 20 characters)
                    # We also ignore posts that are just links
                    if len(clean_text) > 20 and "http" not in clean_text:
                        collected_data.append({'text': clean_text})

                total_collected += len(response.posts)
                cursor = response.cursor

                # SAVE CHUNK: Write to CSV to prevent memory loss
                if len(collected_data) >= chunk_size:
                    filename = f"general_bsky_posts_part{part_num}.csv"
                    pd.DataFrame(collected_data).to_csv(filename, index=False)
                    print(f"✅ Saved {len(collected_data)} posts to {filename}. Total so far: {total_collected}")

                    collected_data = []  # Empty list for next chunk
                    part_num += 1

                # If no more posts for this specific stop word, move to the next word
                if not cursor:
                    break

                # Rate limit protection
                time.sleep(1.5)

            except Exception as e:
                print(f"\n⚠️ Error encountered: {e}")
                print("Pausing for 10 seconds before retrying or switching words...")
                time.sleep(10)
                break  # Break inner loop, move to the next stop word

    # Save any remaining posts that didn't fill the final chunk
    if collected_data:
        filename = f"general_bsky_posts_part{part_num}.csv"
        pd.DataFrame(collected_data).to_csv(filename, index=False)
        print(f"✅ Saved final {len(collected_data)} posts to {filename}.")

    print(f"\n🎉 Finished! Successfully scraped {total_collected} general posts.")


if __name__ == "__main__":
    # Let's pull 10,000 completely random, general posts.
    # It will save a new file to your folder every 1,000 posts.
    scrape_general_bluesky_posts(total_target=10000, chunk_size=1000)