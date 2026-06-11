import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import re
import random
from torch.utils.data import Dataset, DataLoader
import time
import math
from nltk.translate.bleu_score import corpus_bleu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def clean_side_punctuation(tokens):
    cleaned_tokens = []
    for token in tokens:
        if not re.match(r'^([$€¥\d]|&)', token):
            token = re.sub(r'^[^\w$%€¥&]+', '', token)
            
        if not re.search(r'(\d%|s\'|&)$', token):
            token = re.sub(r'[^\w$%€¥&]+$', '', token)
            
        cleaned_tokens.append(token)
        
    return cleaned_tokens

def clean_side_vi_punctuation(tokens):
    patterns = [
        r'^\$',
        r'^€$',
        r'^\d+%$',
        r'^u\.s\.$',
        r'^❤$',
        r'^🌹$', r'^🌷$',
        r'^&$',
        r'^°$',
        r'^\d+ºc$',
        r'^co₂$',
        r'^¥$',
        r'^h₂o$',
    ]
    combined_pattern = re.compile('|'.join(patterns), re.IGNORECASE)

    cleaned_tokens = []
    for token in tokens:
        if combined_pattern.match(token):
            cleaned_tokens.append(token)
            continue

        if not re.match(r'^([$€¥\d]|&)', token):
            token = re.sub(r'^[^\w$%€¥&]+', '', token)
            
        if not re.search(r'(\d%|s\'|&)$', token):
            token = re.sub(r'[^\w$%€¥&]+$', '', token)
            
        cleaned_tokens.append(token)
        
    return cleaned_tokens

def clean_text(line, clean_punctuation):
    tokens = line.lower().strip().split()
    return clean_punctuation(tokens)

class LangVocab:
    def __init__(self, name):
        self.name = name
        self.word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.n_words = 4

    def add_sentence(self, sentence_tokens):
        for word in sentence_tokens:
            if word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

def build_vocab(en_path, vi_path):
    print("Đang đọc dữ liệu...")
    with open(en_path, 'r', encoding='utf-8') as f_en, open(vi_path, 'r', encoding='utf-8') as f_vi:
        en_lines = f_en.readlines()
        vi_lines = f_vi.readlines()
        
    en_vocab = LangVocab("English")
    vi_vocab = LangVocab("Vietnamese")
    
    pairs = []
    for en_line, vi_line in zip(en_lines, vi_lines):
        en_tokens = clean_text(en_line, clean_side_punctuation)
        vi_tokens = clean_text(vi_line, clean_side_vi_punctuation)
        
        en_vocab.add_sentence(en_tokens)
        vi_vocab.add_sentence(vi_tokens)
        
        pairs.append((vi_tokens, en_tokens))
        
    print(f"Số lượng câu: {len(pairs)}")
    print(f"Vocab tiếng Anh: {en_vocab.n_words} từ")
    print(f"Vocab tiếng Việt: {vi_vocab.n_words} từ")
    return pairs, en_vocab, vi_vocab

class TranslationDataset(Dataset):
    def __init__(self, pairs, en_vocab, vi_vocab, max_len=50):
        self.pairs = pairs
        self.en_vocab = en_vocab
        self.vi_vocab = vi_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def encode_and_pad(self, tokens, vocab):
        idx_seq = [vocab.word2idx["<SOS>"]]
        for word in tokens[:self.max_len - 2]:
            idx_seq.append(vocab.word2idx.get(word, vocab.word2idx["<UNK>"]))
        idx_seq.append(vocab.word2idx["<EOS>"])
        
        pad_len = self.max_len - len(idx_seq)
        idx_seq.extend([vocab.word2idx["<PAD>"]] * pad_len)
        return torch.tensor(idx_seq, dtype=torch.long)

    def __getitem__(self, idx):
        en_tokens, vi_tokens = self.pairs[idx]
        src_tensor = self.encode_and_pad(en_tokens, self.en_vocab)
        trg_tensor = self.encode_and_pad(vi_tokens, self.vi_vocab)
        return trg_tensor,src_tensor

class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        # Bahdanau Attention sử dụng một lớp Linear để học trọng số
        self.attn = nn.Linear(hid_dim + hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        # hidden: [1, batch_size, hid_dim] (trạng thái ẩn cuối của layer cuối)
        # encoder_outputs: [batch_size, src_len, hid_dim]
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        # Lặp lại hidden state của decoder để khớp với chiều dài câu nguồn
        hidden = hidden[-1].unsqueeze(1).repeat(1, src_len, 1) # [batch_size, src_len, hid_dim]
        
        # Tính năng lượng (energy) giữa decoder hidden và tất cả encoder outputs
        # Công thức: energy = tanh(W * [h_t; H_encoder])
        combined = torch.cat((hidden, encoder_outputs), dim=2)
        energy = torch.tanh(self.attn(combined)) # [batch_size, src_len, hid_dim]
        
        # Tính trọng số attention (alpha)
        attention = self.v(energy).squeeze(2) # [batch_size, src_len]
        
        return F.softmax(attention, dim=1) # Trả về phân phối xác suất chú ý

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        # outputs chứa hidden state của TẤT CẢ các từ trong câu nguồn
        outputs, (hidden, cell) = self.rnn(embedded)
        return outputs, hidden, cell

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        # RNN nhận vào: embedding + context vector
        self.rnn = nn.LSTM(hid_dim + emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(hid_dim * 2 + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input, hidden, cell, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        
        # 1. Tính Attention weights
        a = self.attention(hidden, encoder_outputs) # [batch_size, src_len]
        a = a.unsqueeze(1) # [batch_size, 1, src_len]
        
        # 2. Tạo Context Vector bằng cách nhân trọng số với Encoder outputs
        # Công thức: C = sum(alpha_i * H_i)
        weighted = torch.bmm(a, encoder_outputs) # [batch_size, 1, hid_dim]
        
        # 3. Kết hợp Context Vector với Embedding để đưa vào LSTM
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        
        # 4. Dự đoán từ tiếp theo
        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)), dim=1))
        
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device, vi_vocab):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.vi_vocab = vi_vocab

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # FIX 1: Hứng 3 giá trị (outputs, hidden, cell) từ Encoder
        encoder_outputs, hidden, cell = self.encoder(src)
        
        # Token đầu tiên luôn là <SOS>
        input_token = trg[:, 0]
        
        for t in range(1, trg_len):
            # FIX 2: Truyền thêm encoder_outputs vào Decoder để tính Attention
            output, hidden, cell = self.decoder(input_token, hidden, cell, encoder_outputs)
            
            outputs[:, t] = output
            top1 = output.argmax(1)
            
            # Teacher Forcing logic
            teacher_force = random.random() < teacher_forcing_ratio
            input_token = trg[:, t] if teacher_force else top1
            
        return outputs

    def translate(self, src, mode='greedy', **kwargs):
        self.eval()
        with torch.no_grad():
            if mode == 'greedy':
                return self._greedy_decode(src, **kwargs)
            elif mode == 'beam':
                return self._beam_decode(src, **kwargs)
            elif mode == 'sampling':
                return self._sampling_decode(src, **kwargs)

    # --- HÀM GIẢI MÃ GREEDY ---
    def _greedy_decode(self, src, max_len=50):
        encoder_outputs, hidden, cell = self.encoder(src)
        input_token = torch.tensor([self.vi_vocab.word2idx['<SOS>']]).to(self.device)
        results = []
        
        for _ in range(max_len):
            # Truyền encoder_outputs vào Decoder
            output, hidden, cell = self.decoder(input_token, hidden, cell, encoder_outputs)
            input_token = output.argmax(1)
            if input_token.item() == self.vi_vocab.word2idx['<EOS>']: break
            results.append(input_token.item())
        return results

    # --- HÀM GIẢI MÃ SAMPLING ---
    def _sampling_decode(self, src, max_len=50, temperature=1.0):
        encoder_outputs, hidden, cell = self.encoder(src)
        input_token = torch.tensor([self.vi_vocab.word2idx['<SOS>']]).to(self.device)
        results = []
        
        for _ in range(max_len):
            output, hidden, cell = self.decoder(input_token, hidden, cell, encoder_outputs)
            probs = F.softmax(output / temperature, dim=1)
            input_token = torch.multinomial(probs, 1).squeeze(1)
            if input_token.item() == self.vi_vocab.word2idx['<EOS>']: break
            results.append(input_token.item())
        return results

    # --- HÀM GIẢI MÃ BEAM SEARCH ---
    def _beam_decode(self, src, max_len=50, beam_width=3):
        encoder_outputs, hidden, cell = self.encoder(src)
        start_idx = self.vi_vocab.word2idx['<SOS>']
        end_idx = self.vi_vocab.word2idx['<EOS>']
        
        beams = [(0.0, [start_idx], hidden, cell)]
        
        for _ in range(max_len):
            candidates = []
            for score, seq, h, c in beams:
                if seq[-1] == end_idx:
                    candidates.append((score, seq, h, c))
                    continue
                
                input_token = torch.tensor([seq[-1]]).to(self.device)
                # Truyền encoder_outputs vào đây
                output, next_h, next_c = self.decoder(input_token, h, c, encoder_outputs)
                log_probs = F.log_softmax(output, dim=1)
                
                topk_probs, topk_idx = log_probs.topk(beam_width)
                for i in range(beam_width):
                    candidates.append((score + topk_probs[0][i].item(), 
                                     seq + [topk_idx[0][i].item()], 
                                     next_h, next_c))
            
            beams = sorted(candidates, key=lambda x: x[0], reverse=True)[:beam_width]
            if all(b[1][-1] == end_idx for b in beams): break
            
        return beams[0][1][1:]


def train(model, iterator, optimizer, criterion, clip):
    model.train()
    epoch_loss = 0
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        
        # Output: [batch_size, trg_len, output_dim]
        output = model(src, trg)
        
        # Flatten output để tính loss
        output_dim = output.shape[-1]
        output = output[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(iterator)

def evaluate(model, iterator, criterion, device):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for (src, trg) in iterator:
            src, trg = src.to(device), trg.to(device)
            
            output = model(src, trg, teacher_forcing_ratio=0)
            
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
            
    return epoch_loss / len(iterator)

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def calculate_bleu(model, dataset, vi_vocab, device, max_len=30):
    """Hàm tính BLEU Score trên toàn bộ một Dataset"""
    model.eval()
    targets = []
    predictions = []
    
    print("Đang dịch toàn bộ tập Test để tính BLEU Score, vui lòng đợi...")
    with torch.no_grad():
        for i in range(len(dataset)):
            src_tensor, trg_tensor = dataset[i]
            
            src_tensor = src_tensor.unsqueeze(0).to(device) 
            
            trg_tokens = []
            for token_idx in trg_tensor:
                word = vi_vocab.idx2word[token_idx.item()]
                if word not in ['<SOS>', '<EOS>', '<PAD>']:
                    trg_tokens.append(word)
            targets.append([trg_tokens]) 
            
            pred_indices = model.translate(src_tensor, mode='greedy', max_len=max_len)
            pred_tokens = [vi_vocab.idx2word[idx] for idx in pred_indices]
            
            if '<EOS>' in pred_tokens:
                pred_tokens = pred_tokens[:pred_tokens.index('<EOS>')]
            predictions.append(pred_tokens)
            
    bleu = corpus_bleu(targets, predictions)
    return bleu * 100

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy trên Device: {device}")
    
    EN_PATH = "englishvietnamese-translation/en_sents"
    VI_PATH = "englishvietnamese-translation/vi_sents"

    print("Đang xây dựng từ điển và load dữ liệu...")
    pairs, en_vocab, vi_vocab = build_vocab(EN_PATH, VI_PATH)
    
    MAX_LEN = 30
    full_dataset = TranslationDataset(pairs, en_vocab, vi_vocab, max_len=MAX_LEN)

    train_size = int(0.8 * len(full_dataset))
    val_size = int(0.1 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    INPUT_DIM = vi_vocab.n_words
    OUTPUT_DIM = en_vocab.n_words
    ENC_EMB_DIM = 256
    DEC_EMB_DIM = 256
    HID_DIM = 512
    N_LAYERS = 2
    ENC_DROPOUT = 0.5
    DEC_DROPOUT = 0.5

    attn = Attention(HID_DIM)
    enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, ENC_DROPOUT)
    dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, DEC_DROPOUT, attn)
    model = Seq2Seq(enc, dec, device, en_vocab).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0) 

    EPOCHS = 20
    CLIP = 1.0
    best_valid_loss = float('inf')
    PATIENCE = 5
    patience_counter = 0
    
    print("\n--- BẮT ĐẦU HUẤN LUYỆN ---")
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        train_loss = train(model, train_loader, optimizer, criterion, CLIP)
        valid_loss = evaluate(model, val_loader, criterion, device)
        
        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        # Early Stopping Logic
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            patience_counter = 0 # Reset bộ đếm
            torch.save(model.state_dict(), 'best-seq2seq-model.pt')
            print(f'Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s (Đã lưu mô hình tốt nhất!)')
        else:
            patience_counter += 1
            print(f'Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s (Patience: {patience_counter}/{PATIENCE})')
            
        print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):7.3f}')
        print(f'\t Val. Loss: {valid_loss:.3f} |  Val. PPL: {math.exp(valid_loss):7.3f}')
        
        if patience_counter >= PATIENCE:
            print(f"\n=> EARLY STOPPING KÍCH HOẠT TẠI EPOCH {epoch+1}! Quá trình huấn luyện dừng sớm.")
            break

    print("\n--- ĐÁNH GIÁ CHÍNH THỨC TRÊN TẬP TEST ---")
    model.load_state_dict(torch.load('best-seq2seq-model.pt'))
    
    bleu_score = calculate_bleu(model, test_dataset, vi_vocab, device, max_len=MAX_LEN)
    print(f"-> Điểm BLEU trên tập Test: {bleu_score:.2f} / 100")
    
    print("\n--- TEST THỰC TẾ 3 PHƯƠNG PHÁP ---")
    sample_idx = 42 
    src_tensor, trg_tensor = test_dataset[sample_idx]
    src_tensor = src_tensor.unsqueeze(0).to(device) # Thêm chiều batch_size = 1
    
    # Chuyển tensor ngược lại thành từ (bỏ qua PAD, SOS, EOS)
    en_words = [en_vocab.idx2word[idx.item()] for idx in src_tensor[0] if idx.item() not in [0, 1, 2]]
    vi_words = [vi_vocab.idx2word[idx.item()] for idx in trg_tensor if idx.item() not in [0, 1, 2]]
    
    print(f"Câu gốc (EN): {' '.join(en_words)}")
    print(f"Mục tiêu (VI): {' '.join(vi_words)}")
    print("-" * 30)
    
    greedy_idx = model.translate(src_tensor, mode='greedy', max_len=MAX_LEN)
    print(f"Greedy Search: {' '.join([vi_vocab.idx2word[i] for i in greedy_idx])}")
    
    beam_idx = model.translate(src_tensor, mode='beam', beam_width=5, max_len=MAX_LEN)
    print(f"Beam Search (k=5): {' '.join([vi_vocab.idx2word[i] for i in beam_idx])}")
    
    sample_idx = model.translate(src_tensor, mode='sampling', temperature=0.8, max_len=MAX_LEN)
    print(f"Sampling (T=0.8): {' '.join([vi_vocab.idx2word[i] for i in sample_idx])}")

if __name__ == "__main__":
    main()