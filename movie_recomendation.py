# Import necessary libraries
import pandas as pd
import numpy as np
import ast  # Used to safely evaluate string representations of lists
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# --- Step 1: Load a large external dataset ---
# In this version, we will use the TMDB 5000 Movie Dataset.
# You will need to download the 'tmdb_5000_movies.csv' and 'tmdb_5000_credits.csv'
# files from Kaggle and place them in the same directory as this script.

try:
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')
except FileNotFoundError:
    print("Error: The CSV files were not found.")
    print("Please download 'tmdb_5000_movies.csv' and 'tmdb_5000_credits.csv' from Kaggle")
    print("and place them in the same directory as this script.")
    exit()

# Rename the 'movie_id' column in credits to 'id' to match the movies dataframe
credits.columns = ['id', 'title', 'cast', 'crew']

# Merge the two dataframes on the 'id' column
movies = movies.merge(credits, on='id')

# --- FIX: Handle the duplicate 'title' column from the merge ---
# The merge operation creates 'title_x' (from the movies dataset) and 'title_y'
# (from the credits dataset). We want to keep the one from the movies dataset.
movies = movies.rename(columns={'title_x': 'title'}).drop('title_y', axis=1)

# --- Step 2: Data Preprocessing and Feature Extraction ---
# The 'genres', 'keywords', 'cast', and 'crew' columns are in a stringified JSON format.
# We need to parse them to extract the relevant information.

# Helper function to parse JSON string and extract the 'name' values
def parse_features(json_string):
    if isinstance(json_string, str) and json_string.strip():
        try:
            # Safely evaluate the string to a list of dictionaries
            features = ast.literal_eval(json_string)
            # Extract the 'name' from each dictionary and return as a list
            return [feature['name'] for feature in features]
        except (ValueError, SyntaxError):
            return []
    return []

# Helper function to get the director's name from the 'crew' list
def get_director(crew_json):
    """Parses a JSON string of crew and returns the director's name."""
    if isinstance(crew_json, str) and crew_json.strip():
        try:
            crew_list = ast.literal_eval(crew_json)
            for crew_member in crew_list:
                if crew_member.get('job') == 'Director':
                    return crew_member.get('name')
        except (ValueError, SyntaxError):
            return np.nan
    return np.nan

# Helper function to get the top 3 actors from the 'cast' list
def get_top_actors(cast_list):
    # This function is already robust due to the ast.literal_eval() call below
    actors = [actor['name'] for actor in cast_list[:3]]
    return actors

# Apply the parsing functions to the relevant columns
movies['genres'] = movies['genres'].apply(parse_features)
movies['keywords'] = movies['keywords'].apply(parse_features)
movies['cast'] = movies['cast'].apply(lambda x: get_top_actors(ast.literal_eval(x)) if isinstance(x, str) else [])
# The get_director function is now fixed to handle the stringified JSON
movies['director'] = movies['crew'].apply(get_director)

# Drop any movies with a missing 'overview'
movies.dropna(subset=['overview'], inplace=True)

# Combine all relevant features into a single "soup" string for each movie
def create_soup(row):
    # Joining lists into a single string, separated by spaces
    genres_str = ' '.join(row['genres'])
    keywords_str = ' '.join(row['keywords'])
    cast_str = ' '.join(row['cast'])
    # Convert director name to a string, handling NaN
    director_str = str(row['director']) if pd.notna(row['director']) else ''
    
    # We will use the 'overview', 'genres', 'keywords', 'cast', and 'director'
    # as our combined features.
    return f"{row['overview']} {genres_str} {keywords_str} {cast_str} {director_str}"

# Create the new 'soup' column
movies['soup'] = movies.apply(create_soup, axis=1)

# --- Step 3: Vectorize the combined features using TF-IDF ---
# Now we apply TF-IDF to this new, comprehensive 'soup' column.
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['soup'])

# Print the shape of the new matrix
print(f"Shape of TF-IDF matrix (with combined features): {tfidf_matrix.shape}")

# --- Step 4: Compute the cosine similarity matrix ---
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# --- Step 5: Define the recommendation function ---
# The function remains the same, but it now uses the new, more detailed similarity matrix.
# We reset the index to ensure the mapping from title to index is correct after dropping rows.
movies = movies.reset_index(drop=True)
indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

def get_recommendations(title, cosine_sim=cosine_sim):
    """
    Generates a list of movie recommendations based on a given movie title.
    It returns the top 5 movies most similar to the input movie.
    """
    try:
        idx = indices[title]
    except KeyError:
        return f"Movie '{title}' not found in the dataset. Please check the spelling."

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]

    movie_indices = [i[0] for i in sim_scores]

    return movies['title'].iloc[movie_indices]

# --- Step 6: Test the improved recommendation system ---
# Let's see some recommendations with the real dataset!
print("Enter your type of movie:")
movie=input()
print(get_recommendations(movie))
