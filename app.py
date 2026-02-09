import streamlit as st
st.write("App started")

import pandas as pd
customers=pd.read_csv("Mall_Customers.csv")
#customers.head()
#customers.info()
customers=customers[['Gender', 'Age', 'Spending Score (1-100)']]
#customers.head()
def age_group(age):
  if age<30:
    return 'young'
  elif age<=50:
    return 'adult'
  else:
    return 'senior'
customers['AgeGroup']=customers['Age'].apply(age_group)
def spending_group(score):
  if score<40:
    return "low"
  elif score<=70:
    return "Medium"

  else:
    return 'High'

customers['SpendingGroup']=customers['Spending Score (1-100)'].apply(spending_group)
#customers[['Gender', 'AgeGroup', 'SpendingGroup']].head()

products=pd.read_csv("amazon-data.csv")
#products.head()
products.columns
#products.info()
products=products[['asins', 'name', 'brand', 'categories', 'reviews.text', 'reviews.rating']]
#products.head()
products.isnull().sum()
products['reviews.rating'] = products['reviews.rating'].fillna(0)
products['combined_text'] = (
    products['name'] + ' ' +
    products['brand'] + ' ' +
    products['categories'] + ' ' +
    products['reviews.text']
)
#products[['asins', 'combined_text', 'reviews.rating']].head()
products['combined_text']
import re

# function to clean text
def clean_text(text):
    text = text.lower()                       # lowercase
    text = re.sub(r'[^a-z0-9\s]', '', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip() # remove extra spaces
    return text

# apply to combined_text
products['clean_text'] = products['combined_text'].apply(clean_text)

#products['clean_text'].head()
import re

# function to clean text
def clean_text(text):
    text = text.lower()                       # lowercase
    text = re.sub(r'[^a-z0-9\s]', '', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip() # remove extra spaces
    return text

# apply to combined_text
products['clean_text'] = products['combined_text'].apply(clean_text)

#products['clean_text'].head()
from sklearn.feature_extraction.text import TfidfVectorizer

# create TF-IDF vectorizer
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)

# fit and transform text
tfidf_matrix = tfidf.fit_transform(products['clean_text'])

#print(tfidf_matrix.shape)  # should show (num_products, num_features)
from sklearn.metrics.pairwise import cosine_similarity

# compute similarity between all products
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

#print(cosine_sim.shape)  # (num_products, num_products)
import numpy as np

# Reset index for easy lookup
products = products.reset_index(drop=True)

# Function to recommend similar products
def recommend_products(product_index, top_n=5):
    # Get similarity scores for the given product
    sim_scores = list(enumerate(cosine_sim[product_index]))

    # Sort by similarity score descending
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip the first one (itself)
    sim_scores = sim_scores[1:top_n+1]

    # Get product indices
    product_indices = [i[0] for i in sim_scores]

    # Return recommended product names and similarity score
    return products[['asins', 'name']].iloc[product_indices]
# Example: recommend for the first product
recommend_products(0, top_n=5)
# Sort products by reviews.rating descending
top_products = products.sort_values(by='reviews.rating', ascending=False)
def recommend_for_new_user(age_group, gender, spending_group, top_n=5):
    """
    Recommend products for a new user based on their profile
    """
    # Step 1: pick top-rated products
    if spending_group == 'High':
        recommended = top_products.head(50)
    elif spending_group == 'Medium':
        recommended = top_products.iloc[50:150]
    else:  # Low
        recommended = top_products.iloc[150:250]

    # Optional: filter by gender/agegroup using categories (if needed)
    # For now, we skip filtering to keep simple

    # Step 2: pick top N randomly from the chosen slice
    recommended = recommended.sample(n=top_n, random_state=42)

    return recommended[['asins', 'name']]
# Example: New user, Female, Young, High spender
recommend_for_new_user('Young', 'Female', 'High', top_n=5)
import numpy as np

# Number of users
num_users = 50

# Randomly assign a user ID to each product rating
np.random.seed(42)
products['user_id'] = np.random.randint(1, num_users+1, size=len(products))

#products[['user_id', 'asins', 'reviews.rating']].head()
user_item_matrix = products.pivot_table(
    index='user_id',       # users as rows
    columns='asins',       # products as columns
    values='reviews.rating'
)

user_item_matrix = user_item_matrix.fillna(0)
#user_item_matrix.head()
from sklearn.metrics.pairwise import cosine_similarity

# similarity between products based on user ratings
item_similarity = cosine_similarity(user_item_matrix.T)  # transpose to get products

# Convert to DataFrame
item_similarity_df = pd.DataFrame(item_similarity, index=user_item_matrix.columns, columns=user_item_matrix.columns)
def collaborative_recommend(product_id, top_n=5):
    if product_id not in item_similarity_df:
        return "Product not in matrix"

    sim_scores = item_similarity_df[product_id].sort_values(ascending=False)

    # Skip itself
    sim_scores = sim_scores.drop(product_id)

    # Return top N
    recommended_products = sim_scores.head(top_n).index
    return products[products['asins'].isin(recommended_products)][['asins', 'name']]
collaborative_recommend('B00HX0SRXW', top_n=5)
# Example for one product
coll_score = 0.7  # suppose collaborative similarity = 0.7
content_score = 0.5  # suppose content similarity = 0.5

hybrid_score = 0.7 * coll_score + 0.3 * content_score
#print(hybrid_score)
# ------------------------------
# STEP 6: Hybrid Recommendation Function
# ------------------------------
def hybrid_recommend(user_id=None, age_group=None, gender=None, spending_group=None, product_id=None, top_n=5):
    """
    Hybrid recommender combining cold-start and collaborative filtering
    """
    recommendations = pd.DataFrame()

    # CASE 1: New User (cold-start)
    if user_id is None:
        # Cold-start recommendation based on user profile
        recommendations = recommend_for_new_user(age_group, gender, spending_group, top_n*2)

        # Optional: add content-based recommendations from a seed product
        if product_id:
            idx = products[products['asins']==product_id].index[0]
            content_recs = recommend_products(idx, top_n*2)
            recommendations = pd.concat([recommendations, content_recs])

    # CASE 2: Existing User (with history)
    else:
        # Get products rated by this user
        user_rated_products = products[products['user_id']==user_id]['asins'].tolist()

        coll_recs = pd.DataFrame()
        for pid in user_rated_products:
            coll_recs = pd.concat([coll_recs, collaborative_recommend(pid, top_n)])

        coll_recs = coll_recs.drop_duplicates()

        # Add content-based recommendations for products already rated
        content_recs = pd.DataFrame()
        for pid in user_rated_products:
            idx = products[products['asins']==pid].index[0]
            content_recs = pd.concat([content_recs, recommend_products(idx, top_n)])

        recommendations = pd.concat([coll_recs, content_recs])

    # Remove duplicates and return top N
    recommendations = recommendations.drop_duplicates().head(top_n)
    return recommendations
# ------------------------------
# STEP 7: Evaluation & Testing
# ------------------------------

# 1️⃣ Test Cold-Start User (New User)
#print("=== Cold-Start User Recommendations ===")
new_user_recs = hybrid_recommend(
    age_group='Young',
    gender='Female',
    spending_group='High',
    product_id=None,   # optional: seed product for content-based similarity
    top_n=5
)
#print(new_user_recs)

# 2️⃣ Test Existing User (User with history)
#print("\n=== Existing User Recommendations ===")
# Example: using user_id = 10
existing_user_recs = hybrid_recommend(
    user_id=10,
    top_n=5
)
#print(existing_user_recs)

# 3️⃣ Compare Cold-Start vs Existing User
#print("\n=== Comparison ===")
#print("Cold-Start Recommendations:")
#print(new_user_recs[['asins', 'name']])

#print("\nExisting User Recommendations:")
#print(existing_user_recs[['asins', 'name']])

# 4️⃣ Optional: Visualize Recommendations for Cold-Start User
import matplotlib.pyplot as plt

plt.figure(figsize=(8,4))
plt.barh(new_user_recs['name'], range(len(new_user_recs)), color='skyblue')
plt.title('Top 5 Recommendations for New User')
plt.xlabel('Recommendation Rank')
plt.ylabel('Product Name')
plt.gca().invert_yaxis()  # highest rank on top
plt.show()

# 5️⃣ Optional: Visualize Recommendations for Existing User
plt.figure(figsize=(8,4))
plt.barh(existing_user_recs['name'], range(len(existing_user_recs)), color='lightgreen')
plt.title('Top 5 Recommendations for Existing User')
plt.xlabel('Recommendation Rank')
plt.ylabel('Product Name')
plt.gca().invert_yaxis()
plt.show()


st.title("Hybrid Recommendation System")

st.write("Select user type and get recommendations")

user_type = st.radio("User type", ["New User", "Existing User"])

if user_type == "New User":
    age = st.selectbox("Age Group", ["Young", "Adult", "Senior"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    spending = st.selectbox("Spending Group", ["Low", "Medium", "High"])

    if st.button("Recommend"):
        recs = hybrid_recommend(
            age_group=age,
            gender=gender,
            spending_group=spending,
            top_n=5
        )
        st.dataframe(recs)

else:
    user_id = st.number_input("User ID", min_value=1, max_value=50, value=10)

    if st.button("Recommend"):
        recs = hybrid_recommend(
            user_id=user_id,
            top_n=5
        )
        st.dataframe(recs)



