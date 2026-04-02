import streamlit as st
import numpy as np
import h5py
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_legacy_lstm_model(model_path):
    with h5py.File(model_path, "r") as handle:
        model_config = json.loads(handle.attrs["model_config"])
    layers = model_config["config"]["layers"]
    input_length = layers[0]["config"]["batch_shape"][1]
    vocab_size = layers[1]["config"]["input_dim"]

    model = Sequential([
        Input(shape=(input_length,)),
        Embedding(input_dim=vocab_size, output_dim=100),
        LSTM(150, return_sequences=True),
        Dropout(0.2),
        LSTM(100),
        Dense(vocab_size, activation="softmax"),
    ])
    model.load_weights(model_path)
    return model

#Load the LSTM Model
model = load_legacy_lstm_model('next_word_lstm.h5')

# Load the tokenizer from the local corpus to avoid legacy pickle compatibility issues
with open('hamlet.txt', 'r', encoding='utf-8') as handle:
    corpus_text = handle.read().lower()

tokenizer = Tokenizer()
tokenizer.fit_on_texts([corpus_text])

# Function to predict the next word
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = int(np.argmax(predicted, axis=1)[0])
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# streamlit app
st.title("Next Word Prediction With LSTM And Early Stopping")
input_text=st.text_input("Enter the sequence of Words","To be or not to")
if st.button("Predict Next Word"):
    max_sequence_len = model.input_shape[1] + 1  # Retrieve the max sequence length from the model input shape
    next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
    st.write(f'Next word: {next_word}')