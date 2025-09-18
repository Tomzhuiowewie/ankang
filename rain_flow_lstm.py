import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense
from keras.callbacks import ModelCheckpoint
import joblib
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = ['SimHei']  # 指定字体为黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class RunoffPredictionModel:
    def __init__(self, past_window_size: int, future_window_size: int):
        self.past_window_size = past_window_size
        self.future_window_size = future_window_size
        self.model = None
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))

    def _clean_data(self, df_data, method: str = 'ffill'):
        df_data.fillna(method=method, inplace=True)
        df_data.fillna(method='bfill', inplace=True)

    def _create_features(self, df):
        """
        构造3D特征数组：(样本数, 时间步长, 特征数)
        """
        data = df.values
        samples = len(df) - self.past_window_size - self.future_window_size + 1
        features = np.zeros((samples, self.past_window_size, data.shape[1]))
        for i in range(samples):
            features[i] = data[i:i + self.past_window_size]
        return features

    def _create_targets(self, df):
        """
        构造2D目标数组：(样本数, future_window_size * 特征数)
        """
        data = df.values
        samples = len(df) - self.past_window_size - self.future_window_size + 1
        targets = np.zeros((samples, self.future_window_size * data.shape[1]))
        for i in range(samples):
            future_slice = data[i + self.past_window_size:i + self.past_window_size + self.future_window_size]
            targets[i] = future_slice.flatten()
        return targets

    def split_train_test(self, features, targets, split_ratio=0.8):
        train_size = int(len(features) * split_ratio)
        X_train = features[:train_size]
        X_test = features[train_size:]
        y_train = targets[:train_size]
        y_test = targets[train_size:]
        return X_train, X_test, y_train, y_test

    def preprocess_train_data(self, feature_df, target_df, method='ffill'):
        self._clean_data(feature_df, method)
        self._clean_data(target_df, method)
        features = self._create_features(feature_df)
        targets = self._create_targets(target_df)

        # 特征归一化
        samples, time_steps, feat_num = features.shape
        features_2d = features.reshape(samples * time_steps, feat_num)
        features_scaled_2d = self.feature_scaler.fit_transform(features_2d)
        features_scaled = features_scaled_2d.reshape(samples, time_steps, feat_num)

        # 目标归一化
        targets_scaled = self.target_scaler.fit_transform(targets)

        return features_scaled, targets_scaled

    def preprocess_new_data(self, X_data: np.ndarray):
        """
        X_data 形状应为 (past_window_size, 特征数)
        """
        assert X_data.shape[0] == self.past_window_size
        X_scaled_2d = self.feature_scaler.transform(X_data)
        return X_scaled_2d.reshape(1, self.past_window_size, X_data.shape[1])

    def build_model(self, train_X, train_y, units=50):
        model = Sequential()
        model.add(LSTM(units, input_shape=(train_X.shape[1], train_X.shape[2])))
        model.add(Dense(train_y.shape[1]))
        model.compile(loss='mae', optimizer='adam')
        self.model = model

    def train_model(self, train_X, train_y, test_X, test_y, epochs=50, batch_size=72, save_path='best_model.h5'):
        checkpoint = ModelCheckpoint(
            save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1,
            mode='min'
        )
        history = self.model.fit(
            train_X, train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(test_X, test_y),
            verbose=2,
            shuffle=False,
            callbacks=[checkpoint]
        )
        return history

    def predict(self, X):
        predictions = self.model.predict(X)
        return self.restore_ydata(predictions)

    def restore_ydata(self, y):
        return self.target_scaler.inverse_transform(y)

    def sliding_forecast(self, recent_data, days_ahead: int):
        """
        recent_data: DataFrame，形状 (past_window_size, 特征数)，未归一化
        滑动预测未来 days_ahead 天，步长为 future_window_size
        返回 shape (预测步数//future_window_size, future_window_size * 特征数)
        """
        forecast = []
        current_window = recent_data.copy()

        for _ in range(0, days_ahead, self.future_window_size):
            input_data = self.feature_scaler.transform(current_window.values)
            input_data = input_data.reshape(1, self.past_window_size, current_window.shape[1])
            pred = self.model.predict(input_data)
            pred_inverse = self.restore_ydata(pred)[0]
            forecast.append(pred_inverse)

            # 更新窗口：以预测的 q 列替换当前窗口对应的q，其他列保持不变
            pred_reshaped = pred_inverse.reshape(self.future_window_size, current_window.shape[1])
            if 'q' in current_window.columns:
                q_idx = current_window.columns.get_loc('q')
                new_rows = pd.DataFrame(pred_reshaped[:, q_idx], columns=['q'])
                for col in current_window.columns:
                    if col != 'q':
                        new_rows[col] = current_window.iloc[-1][col]
                new_rows = new_rows[current_window.columns]
                current_window = pd.concat([current_window.iloc[self.future_window_size:], new_rows], ignore_index=True)
            else:
                new_rows = pd.DataFrame(pred_reshaped, columns=current_window.columns)
                current_window = pd.concat([current_window.iloc[self.future_window_size:], new_rows], ignore_index=True)

        return np.array(forecast)


def evaluate_predictions(true_y, pred_y):
    rmse = np.sqrt(mean_squared_error(true_y, pred_y))
    mae = mean_absolute_error(true_y, pred_y)
    r2 = r2_score(true_y, pred_y)
    return rmse, mae, r2


def process_excel(file_path):
    df = pd.read_excel(file_path)
    df['tm'] = pd.to_datetime(df['tm'])
    df.set_index('tm', inplace=True)
    df = df.ffill()
    df = df.bfill()
    # daily_df = df.resample('D').agg({'drp': 'sum', 'q': 'mean'})
    return df


if __name__ == '__main__':
    np.random.seed(42)

    data_path = r'./lstm_input/data.xlsx'  # 修改为你的数据路径

    feature_columns = ['drp', 'q']
    target_columns = ['q']

    data_df = process_excel(data_path)
    data_df.reset_index(inplace=True, drop=True)

    feature_df = data_df[feature_columns]
    target_df = data_df[target_columns]

    lstm_model = RunoffPredictionModel(past_window_size=720, future_window_size=72)

    X_data, Y_data = lstm_model.preprocess_train_data(feature_df, target_df, 'ffill')

    X_train, X_test, y_train, y_test = lstm_model.split_train_test(X_data, Y_data, split_ratio=0.8)

    lstm_model.build_model(X_train, y_train, units=50)

    history = lstm_model.train_model(X_train, y_train, X_test, y_test,
                                     epochs=50, batch_size=72, save_path='./models/best_model.h5')

    lstm_model.model = load_model('./models/best_model.h5')

    pre_train = lstm_model.predict(X_train)
    y_train_restore = lstm_model.restore_ydata(y_train)

    pre_test = lstm_model.predict(X_test)
    y_test_restore = lstm_model.restore_ydata(y_test)

    rmse, mae, r2 = evaluate_predictions(y_test_restore[:, 0], pre_test[:, 0])
    print(f"测试集评估指标：RMSE={rmse:.3f}, MAE={mae:.3f}, R²={r2:.3f}")

    joblib.dump(lstm_model.feature_scaler, 'feature_scaler.save')
    joblib.dump(lstm_model.target_scaler, 'target_scaler.save')

    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('训练过程损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()

    start_time = pd.Timestamp('2018/8/2')
    len_time1 = len(pre_train)
    len_time2 = len(pre_test)
    time_range1 = pd.date_range(start_time, periods=len_time1, freq='D')
    time_range2 = pd.date_range(time_range1[-1] + pd.Timedelta(days=1), periods=len_time2, freq='D')

    plt.figure(figsize=(15, 6))
    plt.plot(time_range1, pre_train[:, 0], label='训练集预测值', color='red')
    plt.plot(time_range1, y_train_restore[:, 0], label='训练集真实值', color='black', linestyle=':')
    plt.xlabel('时间')
    plt.ylabel('径流量')
    plt.title('训练集径流量预测')
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(15, 6))
    plt.plot(time_range2, pre_test[:, 0], label='测试集预测值', color='red')
    plt.plot(time_range2, y_test_restore[:, 0], label='测试集真实值', color='black', linestyle=':')
    plt.xlabel('时间')
    plt.ylabel('径流量')
    plt.title('测试集径流量预测')
    plt.legend()
    plt.grid(True)
    plt.show()

    recent_data = feature_df.iloc[-30:].copy()
    forecast = lstm_model.sliding_forecast(recent_data, days_ahead=7)
    print("未来7天径流预测（每3天一组，3步预测）:")
    print(forecast)
