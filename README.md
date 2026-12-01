# Student Dropout and Performance Predictor

The dataset has 4,424 students, no missing values or duplicates, and a 32.1% dropout rate. Six second-semester features were separated out, giving an Early warning model (30 features) and a Full model (36 features)."

Draft insights for the README
Unpaid fees are the strongest warning sign. Students whose tuition fees were not up to date dropped out at 86.6%, against 24.7% for those who were up to date (about 3.5 times higher). They are only 12% of students, but account for roughly a third of all dropouts.
Failing the first semester predicts dropout. Students who passed no units in the 1st semester dropped out at 79.4%, and those who passed 1 to 2 units at 71.4%. These two groups (about 23% of students) account for more than half of all dropouts.
Scholarships protect. Scholarship holders dropped out at 12.2%, against 38.7% for the rest (about 3 times lower).
Debtors are at high risk. Students with outstanding debt dropped out at 62.0%, against 28.3% for others.
Older students drop out more. The rate rises from 21% for those aged 19 or under to about 55% for those over 25. Mature students may balance work and study.
Passing 7 or 8 units in the 1st semester gives the lowest dropout (7.4%). The rate rises again to 18% for students passing 9 or more, which is a small group (244). Don't explain that rise without more evidence. Note it as something to check.
Men drop out more than women (about 45% against 25.1%, once you confirm the male figure). This may partly reflect which courses men choose, so it needs care, as explained below.

These are associations, not causes. Unpaid fees may be a symptom of financial stress, not the reason students leave.
Gender and age are sensitive. A model that flags students using gender or age could be unfair. In Phase 7 you'll run fairness checks across gender and age groups, and you can also decide whether to keep these features in the model. The guide already asks for this in the Limitations section.

## Key findings from the data

- 4,424 students, no missing values or duplicates; 32.1% dropped out.
- Students whose tuition fees were not up to date dropped out at 86.6%, against 24.7% for those up to date (3.5x higher). They are 12% of students but about a third of all dropouts.
- Students who passed no units in the 1st semester dropped out at 79.4%; passing 1-2 units gave 71.4%. Passing 7-8 units gave 7.4%.
- Scholarship holders dropped out at 12.2% against 38.7% for the rest.
- Debtors dropped out at 62.0% against 28.3%.
- Dropout rises with age: 21.0% for ages 19 or under, 59.8% for ages 26-30.
- Men dropped out at 45.1% against 25.1% for women.
- Academic performance has the strongest correlation with dropout (2nd semester grade -0.57, 1st semester grade -0.48), followed by fees up to date (-0.43).
- These are associations, not causes. Gender and age are sensitive attributes, so fairness is checked after modelling.