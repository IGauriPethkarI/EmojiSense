import time
import pandas as pd
from atproto import Client

import os
from dotenv import load_dotenv

load_dotenv()

BLUESKY_HANDLE = os.getenv('BLUESKY_HANDLE')
BLUESKY_APP_PASSWORD = os.getenv('BLUESKY_APP_PASSWORD')

def scrape_contextual_sarcasm(query, label, total_target=500, output_file="contextual_data.csv"):
    print(f"\n--- Starting Context-Aware Scrape for: '{query}' ---")

    client = Client()
    client.login(BLUESKY_HANDLE, BLUESKY_APP_PASSWORD)

    collected_data = []
    cursor = None

    while len(collected_data) < total_target:
        try:
            # Fetch the base posts
            response = client.app.bsky.feed.search_posts(
                {'q': query, 'limit': 50, 'cursor': cursor}
            )

            for post in response.posts:
                if len(collected_data) >= total_target:
                    break

                post_text = post.record.text.replace(query, '').strip()
                author_handle = post.author.handle
                parent_text = "No Context (Original Post)"

                # If the post is too short or just a link, skip it
                if len(post_text) < 10 or "http" in post_text:
                    continue

                # Check if this post is a reply to someone else
                if hasattr(post.record, 'reply') and post.record.reply:
                    parent_uri = post.record.reply.parent.uri
                    try:
                        # Follow the URI to grab the parent post's text
                        thread_resp = client.get_post_thread(uri=parent_uri, depth=0, parent_height=0)
                        if hasattr(thread_resp.thread, 'post'):
                            parent_text = thread_resp.thread.post.record.text.strip()
                    except Exception:
                        parent_text = "[Parent Deleted/Private]"

                # Append the fully enriched data
                collected_data.append({
                    'author': author_handle,
                    'parent_context': parent_text,
                    'target_post': post_text,
                    'label': label
                })

                # Print to terminal so you can watch it learn context in real-time
                print(f"✅ Grabbed post {len(collected_data)}/{total_target}")

                # Crucial: Sleep so we don't get banned for API spamming
                time.sleep(0.5)

            cursor = response.cursor
            if not cursor:
                break

        except Exception as e:
            print(f"⚠️ Rate limit hit or error: {e}. Sleeping for 15 seconds...")
            time.sleep(15)

    # Save to CSV
    df = pd.DataFrame(collected_data)
    df.to_csv(output_file, index=False)
    print(f"\n🎉 Saved {len(df)} context-enriched posts to {output_file}!")

if __name__ == "__main__":
    # Scrape 500 Contextual Sarcastic Posts
    scrape_contextual_sarcasm(query="#sarcasm", label=1, total_target=500, output_file="context_sarcastic.csv")
    time.sleep(10)
    # Scrape 500 Contextual Normal Posts
    scrape_contextual_sarcasm(query="today", label=0, total_target=500, output_file="context_normal.csv")