import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import math
import re
import time
from collections import Counter

PAD_TOKEN = '<PAD>'
UNK_TOKEN = '<UNK>'
PAD_IDX = 0
UNK_IDX = 1

def preprocess_text(text):
    """Làm sạch và tách từ đơn giản"""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.split()

def build_vocab(texts, min_freq=2):
    """Xây dựng từ điển từ tập Train"""
    counter = Counter()
    for text in texts:
        counter.update(preprocess_text(text))
    
    vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=128):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = preprocess_text(self.texts[idx])
        indices = [self.vocab.get(token, UNK_IDX) for token in tokens]
        
        # Cắt hoặc đệm (Padding)
        if len(indices) > self.max_len:
            indices = indices[:self.max_len]
        else:
            indices = indices + [PAD_IDX] * (self.max_len - len(indices))
            
        # Ép kiểu nhãn về số nguyên (Bắt buộc cho CrossEntropyLoss)
        label = int(self.labels[idx])
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class SentimentTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, num_layers=2, dim_feedforward=256, dropout=0.2, num_classes=3):
        super().__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, src, src_key_padding_mask=None):
        # src: (batch_size, seq_len)
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        
        # Đi qua Transformer Encoder
        encoder_output = self.transformer_encoder(src, src_key_padding_mask=src_key_padding_mask)
        
        # Mean Pooling (Chỉ lấy trung bình các từ thật, bỏ qua token PAD)
        if src_key_padding_mask is not None:
            mask = ~src_key_padding_mask.unsqueeze(-1)
            sum_embeddings = torch.sum(encoder_output * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        else:
            pooled_output = encoder_output.mean(dim=1)
            
        pooled_output = self.dropout(pooled_output)
        output = self.fc(pooled_output)
        return output

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    epoch_loss, correct, total = 0, 0, 0
    
    for texts, labels in dataloader:
        texts, labels = texts.to(device), labels.to(device)
        padding_mask = (texts == PAD_IDX).to(device)
        
        optimizer.zero_grad()
        outputs = model(texts, src_key_padding_mask=padding_mask)
        loss = criterion(outputs, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += loss.item()
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        
    return epoch_loss / len(dataloader), correct / total

def evaluate_epoch(model, dataloader, criterion, device):
    model.eval()
    epoch_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for texts, labels in dataloader:
            texts, labels = texts.to(device), labels.to(device)
            padding_mask = (texts == PAD_IDX).to(device)
            
            outputs = model(texts, src_key_padding_mask=padding_mask)
            loss = criterion(outputs, labels)
            
            epoch_loss += loss.item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
    return epoch_loss / len(dataloader), correct / total



def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Đang chạy trên thiết bị: {device}")

    df = pd.read_csv('sentiment_data.csv')
    texts = df['Comment'].values
    labels = df['Sentiment'].values
    print(f"[*] Đã load {len(df)} dòng dữ liệu từ CSV.")

    unique_labels = sorted(list(set(labels)))
    label_mapping = {val: idx for idx, val in enumerate(unique_labels)}
    mapped_labels = np.array([label_mapping[l] for l in labels])
    NUM_CLASSES = len(label_mapping)
    print(f"[*] Ánh xạ nhãn tự động: {label_mapping} (Tổng cộng {NUM_CLASSES} classes)")

    split_idx = int(len(texts) * 0.8)
    train_texts, test_texts = texts[:split_idx], texts[split_idx:]
    train_labels, test_labels = mapped_labels[:split_idx], mapped_labels[split_idx:]
    
    vocab = build_vocab(train_texts, min_freq=2)
    print(f"[*] Kích thước từ điển: {len(vocab)} từ")
    
    MAX_LEN = 64
    BATCH_SIZE = 32
    
    train_dataset = SentimentDataset(train_texts, train_labels, vocab, max_len=MAX_LEN)
    test_dataset = SentimentDataset(test_texts, test_labels, vocab, max_len=MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = SentimentTransformer(
        vocab_size=len(vocab), 
        d_model=128,          # Chiều không gian vector
        n_heads=4,            # Số lượng luồng Attention
        num_layers=6,         # Số khối Encoder
        dim_feedforward=256,
        dropout=0.3,          # Chống Overfitting
        num_classes=NUM_CLASSES
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()
    
    EPOCHS = 10
    best_valid_acc = 0
    
    print("\n" + "="*40)
    print("BẮT ĐẦU HUẤN LUYỆN TRANSFORMER")
    print("="*40)
    
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        valid_loss, valid_acc = evaluate_epoch(model, test_loader, criterion, device)
        
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            torch.save(model.state_dict(), 'best_sentiment_transformer.pt')
            
        secs = int(time.time() - start_time)
        print(f"Epoch {epoch+1:02} | Thời gian: {secs}s")
        print(f" >> Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f" >> Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_acc*100:.2f}%")
        
    print("\n[*] Đã lưu mô hình tốt nhất với độ chính xác: {:.2f}%".format(best_valid_acc*100))

if __name__ == "__main__":
    main()