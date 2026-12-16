from enum import StrEnum


class Confidence(StrEnum):
    """How much a stage trusts the label it assigned."""

    SURE = 'sure'
    UNSURE = 'unsure'


class Stage(StrEnum):
    """The stage of the cascade that assigned a label."""

    EMBEDDING = 'embedding'
    LLM_ROUND_1 = 'llm_round_1'
    LLM_ROUND_2 = 'llm_round_2'


NATION_LABELS: list[str] = [
    'Afghanistan', 'Albania', 'Algeria', 'Andorra', 'Angola', 'Antigua and Barbuda', 'Argentina',
    'Armenia', 'Australia', 'Austria', 'Azerbaijan', 'Bahamas', 'Bahrain', 'Bangladesh', 'Barbados',
    'Belarus', 'Belgium', 'Belize', 'Benin', 'Bhutan', 'Bolivia', 'Bosnia and Herzegovina', 'Botswana',
    'Brazil', 'Brunei', 'Bulgaria', 'Burkina Faso', 'Burundi', 'Cambodia', 'Cameroon', 'Canada',
    'Cape Verde', 'Central African Republic', 'Chad', 'Chile', 'China', 'Colombia', 'Comoros',
    'Congo', 'Costa Rica', 'Croatia', 'Cuba', 'Cyprus', 'Czech Republic',
    'Democratic Republic of the Congo', 'Denmark', 'Djibouti', 'Dominica', 'Dominican Republic',
    'Ecuador', 'Egypt', 'El Salvador', 'Equatorial Guinea', 'Eritrea', 'Estonia', 'Eswatini',
    'Ethiopia', 'Fiji', 'Finland', 'France', 'Gabon', 'Gambia', 'Georgia', 'Germany', 'Ghana',
    'Greece', 'Grenada', 'Guatemala', 'Guinea', 'Guinea-Bissau', 'Guyana', 'Haiti', 'Honduras',
    'Hungary', 'Iceland', 'India', 'Indonesia', 'Iran', 'Iraq', 'Ireland', 'Israel', 'Italy',
    'Ivory Coast', 'Jamaica', 'Japan', 'Jordan', 'Kazakhstan', 'Kenya', 'Kiribati', 'Kosovo',
    'Kuwait', 'Kyrgyzstan', 'Laos', 'Latvia', 'Lebanon', 'Lesotho', 'Liberia', 'Libya',
    'Liechtenstein', 'Lithuania', 'Luxembourg', 'Madagascar', 'Malawi', 'Malaysia', 'Maldives',
    'Mali', 'Malta', 'Marshall Islands', 'Mauritania', 'Mauritius', 'Mexico', 'Micronesia',
    'Moldova', 'Monaco', 'Mongolia', 'Montenegro', 'Morocco', 'Mozambique', 'Myanmar', 'Namibia',
    'Nauru', 'Nepal', 'Netherlands', 'New Zealand', 'Nicaragua', 'Niger', 'Nigeria', 'North Korea',
    'North Macedonia', 'Norway', 'Oman', 'Pakistan', 'Palau', 'Palestine', 'Panama',
    'Papua New Guinea', 'Paraguay', 'Peru', 'Philippines', 'Poland', 'Portugal', 'Qatar', 'Romania',
    'Russia', 'Rwanda', 'Saint Kitts and Nevis', 'Saint Lucia', 'Saint Vincent and the Grenadines',
    'Samoa', 'San Marino', 'Sao Tome and Principe', 'Saudi Arabia', 'Senegal', 'Serbia',
    'Seychelles', 'Sierra Leone', 'Singapore', 'Slovakia', 'Slovenia', 'Solomon Islands', 'Somalia',
    'South Africa', 'South Korea', 'South Sudan', 'Spain', 'Sri Lanka', 'Sudan', 'Suriname',
    'Sweden', 'Switzerland', 'Syria', 'Taiwan', 'Tajikistan', 'Tanzania', 'Thailand', 'Timor-Leste',
    'Togo', 'Tonga', 'Trinidad and Tobago', 'Tunisia', 'Turkey', 'Turkmenistan', 'Tuvalu', 'Uganda',
    'Ukraine', 'United Arab Emirates', 'United Kingdom', 'United States', 'Uruguay', 'Uzbekistan',
    'Vanuatu', 'Vatican City', 'Venezuela', 'Vietnam', 'Yemen', 'Zambia', 'Zimbabwe',
]


TAXONOMY_LABELS: list[str] = [
    'Chief Executives, Senior Officials and Legislators',
    'Administrative and Commercial Managers',
    'Production and Specialised Services Managers',
    'Hospitality, Retail and Other Services Managers',
    'Science and Engineering Professionals',
    'Health Professionals',
    'Teaching Professionals',
    'Business and Administration Professionals',
    'Information and Communications Technology Professionals',
    'Legal, Social and Cultural Professionals',
    'Science and Engineering Associate Professionals',
    'Health Associate Professionals',
    'Business and Administration Associate Professionals',
    'Legal, Social, Cultural and Related Associate Professionals',
    'Information and Communications Technicians',
    'General and Keyboard Clerks',
    'Customer Services Clerks',
    'Numerical and Material Recording Clerks',
    'Other Clerical Support Workers',
    'Personal Services Workers',
    'Sales Workers',
    'Personal Care Workers',
    'Protective Services Workers',
    'Market-oriented Skilled Agricultural Workers',
    'Market-oriented Skilled Forestry, Fishery and Hunting Workers',
    'Subsistence Farmers, Fishers, Hunters and Gatherers',
    'Building and Related Trades Workers',
    'Metal, Machinery and Related Trades Workers',
    'Handicraft and Printing Workers',
    'Electrical and Electronic Trades Workers',
    'Food Processing, Wood Working, Garment and Other Craft and Related Trades Workers',
    'Stationary Plant and Machine Operators',
    'Assemblers',
    'Drivers and Mobile Plant Operators',
    'Cleaners and Helpers',
    'Agricultural, Forestry and Fishery Labourers',
    'Labourers in Mining, Construction, Manufacturing and Transport',
    'Food Preparation Assistants',
    'Street and Related Sales and Services Workers',
    'Refuse Workers and Other Elementary Workers',
    'Armed Forces Occupations',
    'Other / Not Classifiable',
]
