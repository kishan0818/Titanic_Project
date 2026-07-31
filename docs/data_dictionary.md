# Data Dictionary

This document defines the schema, properties, and business meanings of all variables in the Titanic dataset.

---

## 1. Column Profiles

### PassengerId
* **Name**: PassengerId
* **Description**: Unique sequential integer index key.
* **Data Type**: Int64
* **Allowed Values**: $[1, 891]$ (in raw training set)
* **Missing %**: 0.00%
* **Example Values**: `1`, `45`, `891`
* **Business Meaning**: System-assigned primary index for identifying passenger records. It has no physical link to survival.

---

### Survived
* **Name**: Survived
* **Description**: Binary target indicator for passenger survival.
* **Data Type**: Int64 (Binary)
* **Allowed Values**: 
  - `0` = Deceased / Did not survive
  - `1` = Survived
* **Missing %**: 0.00%
* **Example Values**: `0`, `1`
* **Business Meaning**: Indicates whether the passenger survived the sinking. This is the dependent label for classification models.

---

### Pclass
* **Name**: Pclass
* **Description**: Ticket class representing the socio-economic status of the passenger.
* **Data Type**: Int64 (Ordinal Categorical)
* **Allowed Values**:
  - `1` = Upper Class (1st)
  - `2` = Middle Class (2nd)
  - `3` = Lower Class (3rd)
* **Missing %**: 0.00%
* **Example Values**: `1`, `3`
* **Business Meaning**: Reflects socio-economic standing and cabin location. First-class passengers were situated on upper decks close to lifeboats, resulting in higher survival rates.

---

### Name
* **Name**: Name
* **Description**: Full name of the passenger, including title and family group indicators.
* **Data Type**: Object (String text)
* **Allowed Values**: Unique text strings
* **Missing %**: 0.00%
* **Example Values**: `"Braund, Mr. Owen Harris"`, `"Heikkinen, Miss. Laina"`
* **Business Meaning**: Passenger identity. Title extraction (e.g. Mr., Mrs., Master) reveals social status, marital status, and age groups.

---

### Sex
* **Name**: Sex
* **Description**: Gender of the passenger.
* **Data Type**: Object (String categorical)
* **Allowed Values**: `male`, `female`
* **Missing %**: 0.00%
* **Example Values**: `male`, `female`
* **Business Meaning**: Biological gender. Under the maritime evacuation protocol ("women and children first"), females had high lifeboat priority.

---

### Age
* **Name**: Age
* **Description**: Age of the passenger in years. Fractional values indicate infants (< 1 year).
* **Data Type**: Float64
* **Allowed Values**: $[0.42, 80.0]$
* **Missing %**: 19.87%
* **Example Values**: `22.0`, `38.0`, `0.92`
* **Business Meaning**: Passenger age. Children had evacuation priority, making age a strong non-linear factor in survival likelihood.

---

### SibSp
* **Name**: SibSp
* **Description**: Count of siblings and spouses traveling with the passenger aboard the Titanic.
* **Data Type**: Int64 (Discrete Numeric)
* **Allowed Values**: $[0, 8]$
* **Missing %**: 0.00%
* **Example Values**: `0`, `1`, `3`
* **Business Meaning**: Family composition. Describes sibling relationships (brother, sister, stepbrother, stepsister) and spouse relationships (husband, wife).

---

### Parch
* **Name**: Parch
* **Description**: Count of parents and children traveling with the passenger aboard the Titanic.
* **Data Type**: Int64 (Discrete Numeric)
* **Allowed Values**: $[0, 6]$
* **Missing %**: 0.00%
* **Example Values**: `0`, `1`, `2`
* **Business Meaning**: Family composition. Describes generational relationships (mother, father, daughter, son).

---

### Ticket
* **Name**: Ticket
* **Description**: Ticket serial number string.
* **Data Type**: Object (Alphanumeric text)
* **Allowed Values**: Alphanumeric unique strings
* **Missing %**: 0.00%
* **Example Values**: `"A/5 21171"`, `"PC 17599"`, `"113803"`
* **Business Meaning**: Ticket code. Identical tickets indicate group travel or shared family fares.

---

### Fare
* **Name**: Fare
* **Description**: Price paid for the passenger ticket in British Pounds (GBP).
* **Data Type**: Float64
* **Allowed Values**: $[0.0, 512.3292]$
* **Missing %**: 0.00% (in raw training set)
* **Example Values**: `7.25`, `71.2833`, `512.3292`
* **Business Meaning**: Ticket price. Strongly linked to socio-economic class and room deck location. Higher fare values correspond to upper-deck placement and improved access to lifeboats.

---

### Cabin
* **Name**: Cabin
* **Description**: Cabin/Stateroom number identifier.
* **Data Type**: Object (String text)
* **Allowed Values**: Alphanumeric codes (e.g. `C85`, `E46`, `G6`)
* **Missing %**: 77.10%
* **Example Values**: `C85`, `E46`
* **Business Meaning**: Room deck and location code. The leading letter designates the deck (A, B, C, D, E, F, G, T), indicating distance to lifeboat stations.

---

### Embarked
* **Name**: Embarked
* **Description**: Port of embarkation where the passenger boarded the ship.
* **Data Type**: Object (Nominal Categorical)
* **Allowed Values**:
  - `C` = Cherbourg, France
  - `Q` = Queenstown (now Cobh), Ireland
  - `S` = Southampton, England
* **Missing %**: 0.22%
* **Example Values**: `S`, `C`, `Q`
* **Business Meaning**: Geolocation boarding port. Often correlates with class distribution (e.g. Cherbourg boarding had a higher proportion of first-class passengers).
