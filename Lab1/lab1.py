# Лабораторная работа № 1. Сыркин К. Ю., УПАСбд-41

# По заданию Ю. Кашницкого, CC BY-NC-SA 4.0, https://github.com/ulstu/ml

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
# Graphics in SVG format are more sharp and legible
pd.set_option("display.precision", 2)

data = pd.read_csv(Path(__file__).with_name('titanic_train.csv'),
                  index_col='PassengerId')

print(data.head(5))

print(data.describe())

selected = data[(data['Embarked'] == 'C') & (data['Fare'] > 200)]
print('Пассажиров из Шербура с тарифом выше 200:', len(selected))
print(selected.head())

print(selected.sort_values(by='Fare', ascending=False).head())

def age_category(age):
    if pd.isna(age):
        return np.nan
    if age < 30:
        return 1
    if age < 55:
        return 2
    return 3

age_categories = [age_category(age) for age in data.Age]
data['Age_category'] = age_categories

data['Age_category'] = data['Age'].apply(age_category)
print(data['Age_category'].value_counts(dropna=False))

print('\nЗадание 1')

counts = data['Sex'].value_counts()
print(counts.to_string())

print('\nЗадание 2')

classes = pd.crosstab(data['Pclass'], data['Sex'],
                      margins=True, margins_name='Total')
print(classes.to_string())
print('Всего во втором классе:', classes.loc[2, 'Total'])

print('\nЗадание 3')

fare = data['Fare']
print(f'Медиана: {fare.median():.2f}')
print(f'Стандартное отклонение: {fare.std(ddof=1):.2f}')
print(f'Среднее: {fare.mean():.2f}')

print('\nЗадание 4')

ages = data.groupby('Survived')['Age'].agg(['count', 'mean'])
print(ages.round(2).to_string())
print('Пропуски:', data['Age'].isna().sum())

print('\nЗадание 5')

young = data.loc[data['Age'] < 30, 'Survived']
old = data.loc[data['Age'] > 60, 'Survived']
for label, group in [('До 30', young), ('Старше 60', old)]:
    print(label, group.sum(), 'из', len(group),
          f'({group.mean():.1%})')

print('\nЗадание 6')

sex = data.groupby('Sex')['Survived']
result = sex.agg(['sum', 'count'])
result['percent'] = (sex.mean() * 100).round(1)
print(result.to_string())

print('\nЗадание 7')

men = data.loc[data['Sex'] == 'male', 'Name']
names = men.str.extract(r',\s*[^.]+\.\s*(\w+)', expand=False)
print(names.value_counts().head(5).to_string())

print('\nЗадание 8')

avg = data.pivot_table(index='Pclass', columns='Sex',
                       values='Age', aggfunc='mean')
avg['All'] = data.groupby('Pclass')['Age'].mean()
print(avg.round(2).to_string())
print('1:', avg.loc[1, 'male'] > 40)
print('2:', avg.loc[1, 'female'] > 40)
print('3:', (avg['male'] > avg['female']).all())
print('4:', (avg['All'].diff().dropna() < 0).all())
