import pandas as pd

def load_offer_data():
    merchants = pd.read_csv('explorating_data/v1/t_merchant.csv') #51 null brand_dk
    offers = pd.read_csv('explorating_data/v1/t_offer.csv') #6 null offer text
    
    activations = pd.read_csv('explorating_data/v1/offer_activation.csv')#not null 
    rewards = pd.read_csv('explorating_data/v1/offer_reward.csv')# not null
    seens = pd.read_csv('explorating_data/v1/offer_seens.csv')# not_null
    
    accounts = pd.read_csv('explorating_data/v1/financial_account.csv')# 164 null product_cd
    segments = pd.read_csv('explorating_data/v1/prizm_segments.csv')# not null
    clients = pd.read_csv('explorating_data/v1/prod_clients.csv')# 154 null gender_cd 9_242 null region
    transactions = pd.read_csv('explorating_data/v1/prod_financial_transaction.csv')# not null
    receipts = pd.read_csv('explorating_data/v1/receipts.csv')# not null

    return merchants, offers, activations, rewards, seens, accounts, segments, clients, transactions, receipts

def get_offer_features(offers):
    offers['start_date'], offers['end_date'] = pd.to_datetime(offers['start_date']), pd.to_datetime(offers['end_date'])
    offers['duration'] = (offers['start_date'] - offers['end_date']).dt.days

    offers = offers[['offer_id', 'offer_text', 'duration']]

    return offers

def get_user_features(clients, segments, receipts, rewards, activations, seens, transactions):
    clients = clients.drop(columns=['region', 'last_activity_day'])
    clients['gender_cd'] = clients['gender_cd'].replace({'M':1, 'F':0})

    #делим категории на бинарные фичи
    segments['segment'] = segments['segment'].apply(lambda x: int(x.split(' ')[1].replace('(', '').replace(')', '')))
    segments['uppermass'] = segments['vip_status'].replace({'not_vip': 0, 'UPPERMASS':1, 'PREMIUM':0, 'PRIVATE':0})
    segments['premium'] = segments['vip_status'].replace({'not_vip': 0, 'UPPERMASS':0, 'PREMIUM':1, 'PRIVATE':0})
    segments['private'] = segments['vip_status'].replace({'not_vip': 0, 'UPPERMASS':0, 'PREMIUM':0, 'PRIVATE':1})
    segments = segments.drop(columns=['region_size', 'vip_status', 'traveler'])

    clients = clients.merge(segments, 'left', 'user_id')

    activations_per_user = activations.value_counts('user_id').reset_index()

    seens_per_user = seens.value_counts('user_id').reset_index()
    seens_per_user = pd.merge(seens_per_user, activations_per_user, 'left', 'user_id')
    seens_per_user['count_y'] = seens_per_user['count_y'] / seens_per_user['count_x']
    seens_per_user = seens_per_user.rename(columns={'count_x':'seens', 'count_y':'conversion_rate'})


    rewards_per_user = rewards.value_counts('user_id').reset_index()
    rewards_per_user = rewards_per_user.rename(columns={'count':'rewards'})

    share_online = transactions.groupby('user_id')['online_transaction_flg'].apply(lambda x: x[x=='Y'].count() / len(x)).reset_index()
    share_online = share_online.rename(columns={'online_transaction_flg':'share_online'})

    receipts['date_operated'] = pd.to_datetime(receipts['date_operated'])
    receipts['items_cost'] = receipts['items_cost'].replace({'10000+':15000, '100-500':300, '0-100':50, '500-2500':1500, '2500-10000':6250})

    receipts['year_month'] = receipts['date_operated'].dt.to_period('M')
    monthly_per_user = receipts.groupby(['user_id', 'year_month'])['items_cost'].sum().reset_index()
    avg_monthly_spend = monthly_per_user.groupby('user_id')['items_cost'].mean().round().reset_index()
    std = monthly_per_user.groupby('user_id')['items_cost'].std().round().reset_index()
    avg_monthly_spend = avg_monthly_spend.rename(columns={'items_cost':'avg_monthly_spend'})
    avg_monthly_spend['std_monthly_spend'] = std['items_cost']

    monthly_frequency = receipts.groupby(['user_id', 'year_month'])['items_cost'].count().reset_index()
    avg_monthly_frequency = monthly_frequency.groupby('user_id')['items_cost'].apply(lambda x: sum(x)/len(x)).reset_index()
    avg_monthly_frequency = avg_monthly_frequency.rename(columns={'items_cost':'avg_monthly_frequency'})

    top_3_categories = receipts.groupby(['user_id', 'category_name'])['items_cost'].sum().reset_index()
    top_3_categories = top_3_categories.sort_values(['user_id', 'category_name'], ascending=[True, False])
    top_3_categories = receipts.groupby('user_id').head(3)
    top_3_categories = top_3_categories.groupby('user_id')['category_name'].apply(lambda x: ' '.join(x)).reset_index()
    top_3_categories = top_3_categories.rename(columns={'category_name':'top_3_categories'})

    clients = (
        clients.merge(top_3_categories, 'left', 'user_id')
        .merge(avg_monthly_spend, 'left', 'user_id')
        .merge(avg_monthly_frequency, 'left', 'user_id')
        .merge(share_online, 'left', 'user_id')
        .merge(rewards_per_user, 'left', 'user_id')
        .merge(seens_per_user, 'left', 'user_id')
    )

    spendings_per_segments = clients[clients['segment'].notna()].groupby('segment')['avg_monthly_spend'].mean().round()

    clients['top_3_categories'] = clients['top_3_categories'].fillna('')
    clients['avg_monthly_spend']= clients['avg_monthly_spend'].fillna(clients['segment'].map(spendings_per_segments)).fillna(clients['avg_monthly_spend'].mean().round())
    clients['std_monthly_spend']= clients['std_monthly_spend'].fillna(0.0)
    clients['avg_monthly_frequency']= clients['avg_monthly_frequency'].fillna(clients['avg_monthly_frequency'].median())
    clients['share_online'] = clients['std_monthly_spend'].fillna(0.0)
    clients['rewards'] = clients['rewards'].fillna(0.0)
    clients['conversion_rate'] = clients['conversion_rate'].fillna(0.0)

    return clients

def clean_data(offers, clients, seens, segments, receipts):
    receipts['category_name'] = receipts['category_name'].replace('"', '')

    #убераем null и дубликаты
    offers['offer_text'] = offers['offer_text'].fillna('сайт не указан')
    offers = offers.drop_duplicates(subset=['merchant_id_offer', 'offer_text', 'start_date', 'end_date'], keep='first')
    clients['gender_cd'] = clients['gender_cd'].fillna('F')
    clients = clients.drop_duplicates(subset=['user_id'])
    offers = offers.drop_duplicates(subset=['offer_id'])

    #убираем клиентов, не смотревших рекламу
    clients = clients[clients['user_id'].isin(seens['user_id'])]
    clients = clients[clients['user_id'].isin(segments['user_id'])]
    clients['last_activity_day'] = pd.to_datetime(clients['last_activity_day'])

    receipts['date_operated'] = pd.to_datetime(receipts['date_operated'])
    receipts['month'] = receipts['date_operated'].dt.to_period('M')
    
    return offers, clients, receipts
    
def get_samples(offers, merchants, transactions, seens, activations, rewards):
    merchants = merchants[merchants['merchant_status'] == 'ACT']
    merchants = merchants[['merchant_id_offer', 'brand_dk']]

    offers = offers.merge(merchants, 'left', 'merchant_id_offer')
    offers = offers.drop_duplicates(subset=['offer_text', 'brand_dk'])
    # merchants = merchants[merchants['merchant_id_offer'].isin(offers['merchant_id_offer'])]



    # Получаем общий пул транзакций по следующим условиям: 
    # 1. Первая транзакция для пары user_id и brand_dk (юзер не был клиентом ранее)
    # 2. Транзакция совершена строго в период действия оффера
    # 3. Транзакции не перемножаются из-за разных офферов с одинаковым brand_dk
    transactions = transactions[transactions['brand_dk'].isin(offers['brand_dk'])]
    transactions = transactions.drop_duplicates(subset=['user_id','brand_dk'])

    transactions = transactions.merge(offers, 'left', 'brand_dk')
    transactions = transactions.drop_duplicates('transaction_id')

    transactions['start_date'], transactions['end_date'] = pd.to_datetime(transactions['start_date']), pd.to_datetime(transactions['end_date'])
    transactions['event_date'] = pd.to_datetime(transactions['event_date'])
    transactions = transactions[(transactions['event_date'] >= transactions['start_date']) & (transactions['event_date'] <= transactions['end_date'])]

    transactions_index = pd.MultiIndex.from_frame(transactions[['user_id', 'offer_id']])
    rewards_index = pd.MultiIndex.from_frame(rewards[['user_id', 'offer_id']]) #Проверяем наличие записи в rewards
    activation_index = pd.MultiIndex.from_frame(activations[['user_id', 'offer_id']]) #Проверяем наличие записи в activations

    general = transactions[transactions_index.isin(activation_index)]
    positive = transactions[transactions_index.isin(rewards_index)]

    general_idx = general.index
    positive_idx = positive.index
    negative_idx = general_idx.difference(positive_idx)
    negative = general.loc[negative_idx]

    #пара юзер-оффер для каждой неповторяющейся транзакции при условии того, что юзер впервые совершает транзакцию у мерчанта, совершил транзакцию в период действия оффера, предварительно 
    #его активировав (есть запись в rewards, что свидетельствует о полном цикле)
    positive = positive[['user_id', 'offer_id']]
    positive['target'] = 1
    negative = negative[['user_id', 'offer_id']]
    negative['target'] = 0

    target_pairs = pd.concat([positive, negative])
    return target_pairs

def create_dataset():
    merchants, offers, activations, rewards, seens, accounts, segments, clients, transactions, receipts = load_offer_data()
    offers, clients, receipts = clean_data(offers=offers, clients=clients, seens=seens, segments=segments, receipts=receipts)
    samples = get_samples(offers, merchants, transactions, seens, activations, rewards)

    clients = get_user_features(clients, segments, receipts, rewards, activations, seens, transactions)
    offers = get_offer_features(offers)

    dataset = (
        samples.merge(clients, 'left', 'user_id')
        .merge(offers, 'left', 'offer_id')
    )

    dataset = dataset.dropna()
    #dataset = dataset.drop(columns=['user_id', 'offer_id'])
    dataset['top_3_categories'] = dataset['top_3_categories'].fillna('None')
    print(dataset.info())
    return dataset

###ВРЕМЕНННО!!!!!!!!!!!!!!!!
def load_dataset():
    dataset = pd.read_csv('dataset_withID.csv')
    dataset['offer_text'], dataset['top_3_categories'] = dataset['offer_text'].fillna('None'), dataset['top_3_categories'].fillna('None')

    print('ДАТАСЕТ ЗАГРУЖЕН')
    return dataset