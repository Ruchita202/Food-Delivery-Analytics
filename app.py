import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------
# PAGE CONFIG
# --------------------
st.set_page_config(page_title="Zomato Recommender", layout="wide")
st.title("🍽️ Zomato Restaurant Recommendation System")

# --------------------
# LOAD DATA
# --------------------
try:
    df = pd.read_csv("zomato_cleaned.csv")
    st.success("✅ Data loaded successfully")
except Exception as e:
    st.error(f"❌ Could not load CSV: {e}")
    st.stop()

# --------------------
# CLEAN UNUSED COLUMN
# --------------------
if "unnamed:_0" in df.columns:
    df = df.drop(columns=["unnamed:_0"])

# --------------------
# FEATURE ENGINEERING
# --------------------
df['features'] = df['cuisines'].fillna("") + " " + df['city'].fillna("")

# --------------------
# BUILD MODEL
# --------------------
@st.cache_data
def build_model(data):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(data['features'])
    return cosine_similarity(tfidf_matrix)

similarity = build_model(df)

# --------------------
# RECOMMENDER FUNCTION
# --------------------
def recommend_restaurants(name, top_n=5):
    idx = df[df['restaurant_name'] == name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = scores[1:top_n+1]
    rec_indexes = [i[0] for i in scores]
    return df[['restaurant_name','cuisines','city','aggregate_rating']].iloc[rec_indexes]

# --------------------
# SIDEBAR
# --------------------
st.sidebar.header("🔍 Search Restaurant")
restaurant_list = sorted(df['restaurant_name'].dropna().unique())
selected_restaurant = st.sidebar.selectbox("Choose a restaurant", restaurant_list)

# --------------------
# MAIN VIEW
# --------------------
st.subheader("📌 Selected Restaurant")

row = df[df['restaurant_name'] == selected_restaurant].iloc[0]
st.write("**Name:**", selected_restaurant)
st.write("**Cuisine:**", row['cuisines'])
st.write("**City:**", row['city'])
st.write("**Rating:**", row['aggregate_rating'])
st.write("**Avg Cost for Two:**", row['average_cost_for_two'])

st.divider()

# --------------------
# BUTTON + OUTPUT
# --------------------
if st.button("✨ Get Recommendations"):
    recs = recommend_restaurants(selected_restaurant)
    st.subheader("🍴 Recommended Restaurants")
    st.dataframe(recs, use_container_width=True)

# --------------------
# FOOTER
# --------------------
st.markdown("---")
st.caption("Food Delivery Analytics Project – Restaurant Recommendation System")
