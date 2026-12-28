"""Step 1 - Clean and merge the three raw files.
Output: results/cities.csv (242 cities), results/countries.csv (87 countries), results/data.json (row counts)."""
import numpy as np
import pandas as pd

from common import RAW, RES, save

# Numbeo-based file: x-codes -> readable names (only the columns we use)
PRICES = {
    "x1": "meal_inexpensive", "x2": "meal_for_2", "x3": "mcmeal", "x4": "beer_restaurant", "x6": "cappuccino",
    "x9": "milk_1l", "x10": "bread_500g", "x11": "rice_1kg", "x12": "eggs_12", "x13": "cheese_1kg",
    "x14": "chicken_1kg", "x15": "beef_1kg", "x16": "apples_1kg", "x17": "banana_1kg", "x19": "tomato_1kg",
    "x20": "potato_1kg", "x23": "water_1_5l", "x29": "transport_pass", "x33": "gasoline_1l",
    "x36": "utilities_85m2", "x37": "mobile_1min", "x38": "internet", "x39": "fitness_club", "x41": "cinema",
    "x48": "rent_1br_center", "x49": "rent_1br_outside", "x50": "rent_3br_center", "x52": "buy_m2_center",
    "x54": "net_salary", "x55": "mortgage_rate"}
ESSENTIAL = ["net_salary", "rent_1br_center", "rent_1br_outside", "cappuccino", "meal_inexpensive",
             "transport_pass", "utilities_85m2"]
# 29 columns summarised by PCA in step 3 (all 30 except one-bedroom centre rent, which defines savings)
PCA_COLS = [c for c in PRICES.values() if c != "rent_1br_center"]

# Teleport lists US cities under their state
US_STATES = {
    "Alabama", "Alaska", "Arizona", "California", "Colorado", "District of Columbia", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kentucky", "Louisiana", "Maine", "Maryland",
    "Massachusetts", "Michigan", "Minnesota", "Missouri", "Montana", "Nebraska", "Nevada", "New Mexico",
    "New York", "North Carolina", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
    "South Carolina", "Tennessee", "Texas", "Utah", "Virginia", "Washington", "Wisconsin"}
UA_COUNTRY_FIX = {"Czechia": "Czech Republic", "Macedonia": "North Macedonia",
                  "Bosnia and Herzegovina": "Bosnia And Herzegovina"}
UA_CITY_FIX = {
    "Bengaluru": "Bangalore", "Kiev": "Kyiv", "Bali": "Denpasar", "Seville": "Sevilla",
    "Tel Aviv": "Tel Aviv-Yafo", "Panama": "Panama City", "Quebec": "Quebec City",
    "Rio De Janeiro": "Rio de Janeiro", "Tampa Bay Area": "Tampa", "Minneapolis-Saint Paul": "Minneapolis",
    "San Francisco Bay Area": "San Jose"}
WHR_COUNTRY_FIX = {
    "Turkey": "Turkiye", "Hong Kong": "Hong Kong S.A.R. of China", "Taiwan": "Taiwan Province of China",
    "Bosnia And Herzegovina": "Bosnia and Herzegovina", "Czech Republic": "Czechia",
    "Trinidad And Tobago": "Trinidad and Tobago"}
UA_SCORES = {
    "Housing": "ua_housing_affordability", "Startups": "ua_startups", "Commute": "ua_commute",
    "Business Freedom": "ua_business_freedom", "Safety": "ua_safety", "Healthcare": "ua_healthcare",
    "Education": "ua_education", "Environmental Quality": "ua_environment", "Economy": "ua_economy",
    "Taxation": "ua_tax_friendliness", "Internet Access": "ua_internet", "Leisure & Culture": "ua_leisure_culture",
    "Tolerance": "ua_tolerance", "Outdoors": "ua_outdoors"}
WHR = {
    "Country name": "whr_country", "Ladder score": "happiness",
    "Explained by: Log GDP per capita": "gdp", "Explained by: Social support": "social_support",
    "Explained by: Healthy life expectancy": "healthy_life", "Explained by: Freedom to make life choices": "freedom",
    "Explained by: Generosity": "generosity", "Explained by: Perceptions of corruption": "low_corruption"}


def main():
    prices = pd.read_csv(RAW / "cost-of-living.csv").rename(columns=PRICES)[
        ["city", "country", "data_quality", *PRICES.values()]]
    ua = pd.read_csv(RAW / "uaScoresDataFrame.csv")
    whr = pd.read_csv(RAW / "WHR2024.csv", encoding="utf-8-sig").rename(columns=WHR)[list(WHR.values())]
    log = {"numbeo_cities": len(prices), "teleport_raw": len(ua), "whr_countries": len(whr)}

    # Teleport: align country and city names with the price file
    state = ua["UA_Country"].str.strip()
    is_us = state.isin(US_STATES) & (ua["UA_Name"] != "Tbilisi")      # Georgia: state vs country
    log["us_rows_fixed"], log["us_states_fixed"] = int(is_us.sum()), int(state[is_us].nunique())
    ua["country"] = np.where(is_us, "United States", state)
    ua["country"] = ua["country"].replace(UA_COUNTRY_FIX)
    ua["city"] = ua["UA_Name"].replace(UA_CITY_FIX)
    ua = ua[~((ua["UA_Name"] == "Portland") & (state == "Maine"))]    # price file has one Portland (Oregon)
    ua = ua.rename(columns={**UA_SCORES, "UA_Continent": "continent"})[
        ["city", "country", "continent", *UA_SCORES.values()]]
    log["teleport_used"] = len(ua)

    m = prices.merge(ua, on=["city", "country"], how="inner", validate="one_to_one")
    log["matched_with_prices"] = len(m)
    log["not_in_prices"] = sorted(set(zip(ua.city, ua.country)) - set(zip(m.city, m.country)))
    m["whr_country"] = m["country"].replace(WHR_COUNTRY_FIX)
    w = m.merge(whr, on="whr_country", how="inner")
    log["with_happiness"], log["no_happiness"] = len(w), sorted(set(m.city) - set(w.city))
    df = w.dropna(subset=ESSENTIAL).reset_index(drop=True)
    log["final_cities"], log["missing_prices"] = len(df), sorted(set(w.city) - set(df.city))
    na = df[list(PRICES.values())].isna()
    log["filled_cells"], log["price_cells"] = int(na.values.sum()), int(na.size)
    log["filled"] = [[df.city[i], c] for c in na for i in np.flatnonzero(na[c])]
    df = df.fillna(df.median(numeric_only=True))

    # Monthly basket of one person, USD
    df["groceries"] = (8 * df.milk_1l + 4 * df.bread_500g + 2 * df.rice_1kg + 3 * df.eggs_12 + df.cheese_1kg
                       + 3 * df.chicken_1kg + df.beef_1kg + 2 * df.apples_1kg + 2 * df.banana_1kg
                       + 2 * df.tomato_1kg + 3 * df.potato_1kg + 10 * df.water_1_5l)
    df["going_out"] = (8 * df.meal_inexpensive + df.meal_for_2 + 15 * df.cappuccino
                       + 4 * df.beer_restaurant + 2 * df.cinema)
    df["bills"] = (df.transport_pass + 0.5 * df.utilities_85m2 + df.internet + 100 * df.mobile_1min
                   + df.fitness_club)
    df["total_cost"] = df.rent_1br_center + df.groceries + df.going_out + df.bills
    df["savings"] = df.net_salary - df.total_cost
    df["salary_minus_rent"] = df.net_salary - df.rent_1br_center
    df["rent_to_salary"] = df.rent_1br_center / df.net_salary
    df = df.sort_values(["country", "city"]).reset_index(drop=True)
    df.to_csv(RES / "cities.csv", index=False)

    # One row per country: median of its cities (happiness and WHR columns are already national)
    num = [c for c in df.select_dtypes("number").columns if c != "data_quality"]
    cty = df.groupby("country")[num].median()
    cty.insert(0, "n_cities", df.groupby("country").size())
    cty.insert(1, "continent", df.groupby("country").continent.agg(lambda s: s.mode().iloc[0]))
    cty.reset_index().to_csv(RES / "countries.csv", index=False)

    log["countries"] = len(cty)
    log["single_city_countries"] = int((cty.n_cities == 1).sum())
    log["us_cities"] = int((df.country == "United States").sum())
    log["cities_by_continent"] = df.continent.value_counts().to_dict()
    log["low_quality_cities"] = int((df.data_quality == 0).sum())
    summary = {}
    for c in ["net_salary", "total_cost", "savings", "happiness", "social_support", "ua_safety", "ua_healthcare",
              "ua_tolerance", "ua_environment"]:
        s = cty[c]
        summary[c] = {"mean": s.mean(), "sd": s.std(), "min": s.min(), "median": s.median(), "max": s.max()}
    log["country_summary"] = summary
    log["n_negative_savings"] = int((cty.savings < 0).sum())
    save("data", log)
    print({k: v for k, v in log.items() if isinstance(v, int)})


if __name__ == "__main__":
    main()
