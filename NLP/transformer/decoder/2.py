import torch
import torch.nn as nn
import torch.optim as optim
import math
import random
from collections import Counter
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import time
import os
from nltk.translate.bleu_score import corpus_bleu

PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3
PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN = '<PAD>', '<UNK>', '<SOS>', '<EOS>'

class LangVocab:
    def __init__(self, name):
        self.name = name
        self.word2idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX, SOS_TOKEN: SOS_IDX, EOS_TOKEN: EOS_IDX}
        self.idx2word = {PAD_IDX: PAD_TOKEN, UNK_IDX: UNK_TOKEN, SOS_IDX: SOS_TOKEN, EOS_IDX: EOS_TOKEN}
        self.n_words = 4

    def build_vocab(self, sentences, min_freq=2):
        counter = Counter()
        for sentence in sentences:
            counter.update(sentence.lower().split())
        
        for word, freq in counter.items():
            if freq >= min_freq:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

def tokenize_and_pad(sentences, vocab, max_len=50):
    tensor_data = []
    for sentence in sentences:
        tokens = sentence.lower().split()
        indices = [SOS_IDX] + [vocab.word2idx.get(w, UNK_IDX) for w in tokens] + [EOS_IDX]
        if len(indices) > max_len:
            indices = indices[:max_len-1] + [EOS_IDX]
        else:
            indices += [PAD_IDX] * (max_len - len(indices))
        tensor_data.append(indices)
    return torch.tensor(tensor_data, dtype=torch.long)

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
        return x + self.pe[:, :x.size(1)]

class Seq2SeqTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, n_heads=8, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_IDX)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_encoder = PositionalEncoding(d_model)
        
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=n_heads, 
            num_encoder_layers=num_encoder_layers, 
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward, 
            dropout=dropout, batch_first=True
        )
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.triu(torch.ones((sz, sz), device=device) * float('-inf'), diagonal=1)
        return mask

    def create_mask(self, src, tgt, device):
        src_seq_len = src.shape[1]
        tgt_seq_len = tgt.shape[1]

        tgt_mask = self.generate_square_subsequent_mask(tgt_seq_len, device)
        src_mask = torch.zeros((src_seq_len, src_seq_len), device=device).type(torch.bool)

        src_padding_mask = (src == PAD_IDX)
        tgt_padding_mask = (tgt == PAD_IDX)
        
        return src_mask, tgt_mask, src_padding_mask, tgt_padding_mask

    def forward(self, src, tgt, device):
        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = self.create_mask(src, tgt, device)
        
        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        
        outs = self.transformer(src_emb, tgt_emb, 
                                src_mask=src_mask, tgt_mask=tgt_mask, 
                                src_key_padding_mask=src_padding_mask, 
                                tgt_key_padding_mask=tgt_padding_mask)
        return self.fc_out(outs)

    def encode(self, src, src_mask, src_padding_mask):
        return self.transformer.encoder(self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model)), 
                                        mask=src_mask, src_key_padding_mask=src_padding_mask)

    def decode(self, tgt, memory, tgt_mask, memory_key_padding_mask):
        return self.transformer.decoder(self.pos_encoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model)), 
                                        memory, tgt_mask=tgt_mask, memory_key_padding_mask=memory_key_padding_mask)


def greedy_search(model, src, device, max_len=50):
    """
    1. Greedy Search: Chọn từ có xác suất cao nhất tại mỗi bước.
    Ưu điểm: Nhanh, đơn giản. Nhược điểm: Dễ bị kẹt ở "tối ưu cục bộ", có thể sinh câu không tự nhiên.
    """
    model.eval()
    src_mask, _, src_padding_mask, _ = model.create_mask(src, src[:, :1], device) # Dummy tgt
    
    with torch.no_grad():
        memory = model.encode(src, src_mask, src_padding_mask)
        tgt_indexes = [SOS_IDX]
        
        for i in range(max_len):
            tgt_tensor = torch.LongTensor(tgt_indexes).unsqueeze(0).to(device)
            tgt_mask = model.generate_square_subsequent_mask(tgt_tensor.size(1), device)
            
            out = model.decode(tgt_tensor, memory, tgt_mask, src_padding_mask)
            out = model.fc_out(out)
            
            next_word = out[:, -1, :].argmax(1).item()
            tgt_indexes.append(next_word)
            
            if next_word == EOS_IDX:
                break
                
    return tgt_indexes

def beam_search(model, src, device, beam_size=3, max_len=50):
    """
    2. Beam Search: Giữ lại Top-K (Beam Size) nhánh có xác suất cao nhất tại mỗi bước.
    Ưu điểm: Tối ưu toàn cục tốt hơn, câu mượt mà hơn. Nhược điểm: Chậm hơn Greedy.
    """
    model.eval()
    src_mask, _, src_padding_mask, _ = model.create_mask(src, src[:, :1], device)
    
    with torch.no_grad():
        memory = model.encode(src, src_mask, src_padding_mask)
        
        beams = [([SOS_IDX], 0.0)]
        
        for _ in range(max_len):
            all_candidates = []
            
            for seq, score in beams:
                if seq[-1] == EOS_IDX:
                    all_candidates.append((seq, score))
                    continue
                    
                tgt_tensor = torch.LongTensor(seq).unsqueeze(0).to(device)
                tgt_mask = model.generate_square_subsequent_mask(tgt_tensor.size(1), device)
                
                out = model.decode(tgt_tensor, memory, tgt_mask, src_padding_mask)
                out = model.fc_out(out)
                
                probs = F.log_softmax(out[:, -1, :], dim=-1).squeeze(0)
                
                topk_probs, topk_idx = torch.topk(probs, beam_size)
                
                for i in range(beam_size):
                    next_word = topk_idx[i].item()
                    new_score = score + topk_probs[i].item()
                    all_candidates.append((seq + [next_word], new_score))
            
            ordered = sorted(all_candidates, key=lambda tup: tup[1], reverse=True)
            beams = ordered[:beam_size]
            
            if all([seq[-1] == EOS_IDX for seq, _ in beams]):
                break
                
    return beams[0][0]

def sampling_search(model, src, device, temperature=1.0, max_len=50):
    """
    3. Sampling (với Temperature): Chọn từ ngẫu nhiên dựa trên phân bố xác suất.
    - Temperature = 1: Lấy mẫu tự nhiên theo xác suất mô hình sinh ra.
    - Temperature < 1: Phân bố sắc nét hơn (Gần giống Greedy, an toàn hơn).
    - Temperature > 1: Tăng độ ngẫu nhiên, sinh ra các từ đa dạng, sáng tạo nhưng có thể sai ngữ pháp.
    """
    model.eval()
    src_mask, _, src_padding_mask, _ = model.create_mask(src, src[:, :1], device)
    
    with torch.no_grad():
        memory = model.encode(src, src_mask, src_padding_mask)
        tgt_indexes = [SOS_IDX]
        
        for i in range(max_len):
            tgt_tensor = torch.LongTensor(tgt_indexes).unsqueeze(0).to(device)
            tgt_mask = model.generate_square_subsequent_mask(tgt_tensor.size(1), device)
            
            out = model.decode(tgt_tensor, memory, tgt_mask, src_padding_mask)
            logits = model.fc_out(out)[:, -1, :]
            
            scaled_logits = logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            
            next_word = torch.multinomial(probs, num_samples=1).item()
            tgt_indexes.append(next_word)
            
            if next_word == EOS_IDX:
                break
                
    return tgt_indexes

def read_data(file_path, max_samples=None):
    """Hàm đọc dữ liệu từ file txt"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")
        
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    sentences = [line.strip() for line in lines if line.strip()]
    
    if max_samples:
        return sentences[:max_samples]
    return sentences

def calculate_bleu(model, dataloader, trg_vocab, device):
    """
    Hàm tính điểm BLEU trên toàn bộ tập dữ liệu (Validation/Test).
    Sử dụng thuật toán Greedy Search để sinh câu dịch nhanh chóng.
    """
    model.eval()
    targets = []
    predictions = []
    
    with torch.no_grad():
        for batch_src, batch_tgt in dataloader:
            batch_src = batch_src.to(device)
            for i in range(batch_src.size(0)):
                src_sentence = batch_src[i].unsqueeze(0)
                real_tgt = batch_tgt[i].tolist()
                
                real_tokens = []
                for idx in real_tgt:
                    if idx == EOS_IDX: 
                        break
                    if idx not in [PAD_IDX, SOS_IDX]:
                        real_tokens.append(trg_vocab.idx2word.get(idx, UNK_TOKEN))
                targets.append([real_tokens])
                
                pred_indices = greedy_search(model, src_sentence, device, max_len=50)
                pred_tokens = []
                for idx in pred_indices:
                    if idx not in [PAD_IDX, SOS_IDX, EOS_IDX]:
                        pred_tokens.append(trg_vocab.idx2word.get(idx, UNK_TOKEN))
                predictions.append(pred_tokens)
                
    bleu_score = corpus_bleu(targets, predictions) * 100
    return bleu_score

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Đang chạy trên thiết bị: {device}")
    
    EN_PATH = "englishvietnamese-translation/en_sents"
    VI_PATH = "englishvietnamese-translation/vi_sents"
    
    print("[*] Đang đọc dữ liệu từ file...")
    MAX_SAMPLES = None
    
    en_sentences = read_data(EN_PATH, max_samples=MAX_SAMPLES)
    vi_sentences = read_data(VI_PATH, max_samples=MAX_SAMPLES)
    
    split_idx = int(len(en_sentences) * 0.9)
    train_en, val_en = en_sentences[:split_idx], en_sentences[split_idx:]
    train_vi, val_vi = vi_sentences[:split_idx], vi_sentences[split_idx:]
    
    print(f"[*] Đã tải {len(en_sentences)} cặp câu. Chia {len(train_en)} Train | {len(val_en)} Val.")
    
    print("[*] Đang xây dựng từ điển (Vocabulary)...")
    en_vocab = LangVocab('en')
    vi_vocab = LangVocab('vi')
    
    en_vocab.build_vocab(train_en, min_freq=2)
    vi_vocab.build_vocab(train_vi, min_freq=2)
    print(f"[*] Kích thước từ điển - Tiếng Anh: {en_vocab.n_words} từ | Tiếng Việt: {vi_vocab.n_words} từ")
    
    model = Seq2SeqTransformer(
        src_vocab_size=en_vocab.n_words, tgt_vocab_size=vi_vocab.n_words,
        d_model=256, n_heads=8, num_encoder_layers=3, num_decoder_layers=3
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    
    print("[*] Đang mã hóa câu thành Tensor...")
    train_src_tensor = tokenize_and_pad(train_en, en_vocab, max_len=50)
    train_tgt_tensor = tokenize_and_pad(train_vi, vi_vocab, max_len=50)
    
    val_src_tensor = tokenize_and_pad(val_en, en_vocab, max_len=50)
    val_tgt_tensor = tokenize_and_pad(val_vi, vi_vocab, max_len=50)
    
    BATCH_SIZE = 64
    train_dataset = TensorDataset(train_src_tensor, train_tgt_tensor)
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    val_dataset = TensorDataset(val_src_tensor, val_tgt_tensor)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    EPOCHS = 30
    best_val_loss = float('inf')
    print("\n[*] BẮT ĐẦU HUẤN LUYỆN...")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        start_time = time.time()
        
        for batch_idx, (batch_src, batch_tgt) in enumerate(train_dataloader):
            batch_src, batch_tgt = batch_src.to(device), batch_tgt.to(device)
            
            optimizer.zero_grad()
            
            tgt_input = batch_tgt[:, :-1]
            tgt_expected = batch_tgt[:, 1:]
            
            output = model(batch_src, tgt_input, device)
            loss = criterion(output.reshape(-1, output.shape[-1]), tgt_expected.reshape(-1))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 100 == 0 and batch_idx > 0:
                print(f"   - Epoch {epoch+1:02} | Batch {batch_idx}/{len(train_dataloader)} | Train Loss tạm: {loss.item():.4f}")
                
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_src, batch_tgt in val_dataloader:
                batch_src, batch_tgt = batch_src.to(device), batch_tgt.to(device)
                
                tgt_input = batch_tgt[:, :-1]
                tgt_expected = batch_tgt[:, 1:]
                
                output = model(batch_src, tgt_input, device)
                loss = criterion(output.reshape(-1, output.shape[-1]), tgt_expected.reshape(-1))
                val_loss += loss.item()
                
        end_time = time.time()
        avg_train_loss = train_loss / len(train_dataloader)
        avg_val_loss = val_loss / len(val_dataloader)
        
        print(f"-> EPOCH {epoch+1:02} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Thời gian: {int(end_time - start_time)}s")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_translator.pt')
            print(f"   [!] Đã lưu mô hình tốt nhất tại Epoch {epoch+1}")
        print("-" * 50)
    
    print("\n[*] Hoàn tất huấn luyện. Bắt đầu so sánh Decoding Strategies:\n")
    
    model.load_state_dict(torch.load('best_translator.pt'))
    
    print("[*] Đang dịch toàn bộ tập Validation để tính BLEU Score (có thể mất vài phút)...")
    start_bleu_time = time.time()
    
    final_bleu = calculate_bleu(model, val_dataloader, vi_vocab, device)
    
    end_bleu_time = time.time()
    print(f" -> ĐIỂM BLEU CHÍNH THỨC: {final_bleu:.2f} / 100 (Thời gian tính: {int(end_bleu_time - start_bleu_time)}s)\n")
    
    test_sentence = "i want to learn machine learning" 
    print(f"Câu gốc (EN): {test_sentence}")
    print("=" * 40)
    
    greedy_res = translate(model, test_sentence, en_vocab, vi_vocab, device, strategy='greedy')
    print(f"[Greedy Search]    : {greedy_res}")
    
    beam_res = translate(model, test_sentence, en_vocab, vi_vocab, device, strategy='beam', beam_size=3)
    print(f"[Beam Search (K=3)]: {beam_res}")
    
    print(f"[Sampling (T=0.5)] : {translate(model, test_sentence, en_vocab, vi_vocab, device, strategy='sampling', temperature=0.5)}")

if __name__ == '__main__':
    main()