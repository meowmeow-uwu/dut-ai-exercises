import pandas as pd
import json
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import random

# 1. Load Vocab
with open('human_vocab.json', 'r', encoding='utf-8') as f:
    human_vocab = json.load(f)
with open('machine_vocab.json', 'r', encoding='utf-8') as f:
    machine_vocab = json.load(f)

# Thêm các token đặc biệt nếu chưa có
# Lưu ý: machine_vocab của bạn đã có <unk> và <eot> (End of Token)

class DateDataset(Dataset):
    def __init__(self, csv_path, human_vocab, machine_vocab, max_len_h=64, max_len_m=12):
        self.df = pd.read_csv(csv_path, header=None)
        self.human_vocab = human_vocab
        self.machine_vocab = machine_vocab
        self.max_len_h = max_len_h
        self.max_len_m = max_len_m

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        h_date, m_date = self.df.iloc[idx]
        
        # Mã hóa Human Date
        h_indices = [self.human_vocab.get(char, self.human_vocab.get(' ', 0)) for char in str(h_date)]
        h_indices = h_indices[:self.max_len_h] + [0] * (self.max_len_h - len(h_indices))
        
        # Mã hóa Machine Date (thêm <eot> ở cuối)
        m_indices = [self.machine_vocab.get(char, 11) for char in str(m_date)]
        m_indices.append(self.machine_vocab['<eot>'])
        m_indices = m_indices[:self.max_len_m] + [0] * (self.max_len_m - len(m_indices))
        
        return torch.LongTensor(h_indices), torch.LongTensor(m_indices)
class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        # 1 hid_dim (Decoder) + 2 hid_dim (Encoder) = 3 * hid_dim
        self.attn = nn.Linear(hid_dim * 3, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        # Repeat decoder hidden state src_len lần
        hidden = hidden[-1].unsqueeze(1).repeat(1, src_len, 1)
        
        # [batch, seq, hid*3] -> [batch, seq, hid]
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        
        attention = self.v(energy).squeeze(2)
        return F.softmax(attention, dim=1)


class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        # Bidirectional=True -> Output sẽ là hid_dim * 2
        self.rnn = nn.LSTM(emb_dim, hid_dim, n_layers, dropout=dropout, 
                           bidirectional=True, batch_first=True)
        # Nén 2 hướng về 1 hướng cho Decoder
        self.fc_hid = nn.Linear(hid_dim * 2, hid_dim)
        self.fc_cell = nn.Linear(hid_dim * 2, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        
        # hidden shape: [n_layers * 2, batch, hid_dim]
        # Lấy hidden layer cuối của 2 hướng và nối lại
        hid_concat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        cell_concat = torch.cat((cell[-2,:,:], cell[-1,:,:]), dim=1)
        
        hidden = torch.tanh(self.fc_hid(hid_concat)).unsqueeze(0)
        cell = torch.tanh(self.fc_cell(cell_concat)).unsqueeze(0)
        
        return outputs, hidden, cell

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        
        # Input cho RNN: Embedding(32) + Context(hid*2=128) = 160
        self.rnn = nn.LSTM(emb_dim + hid_dim * 2, hid_dim, n_layers, dropout=dropout, batch_first=True)
        
        # Input cho FC: RNN_out(hid) + Context(hid*2) + Emb(emb) = hid*3 + emb
        self.fc_out = nn.Linear(hid_dim * 3 + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        
        # 1. Attention
        a = self.attention(hidden, encoder_outputs).unsqueeze(1)
        
        # 2. Context Vector (weighted sum)
        weighted = torch.bmm(a, encoder_outputs) # [batch, 1, hid_dim * 2]
        
        # 3. RNN Input: Cat [embedded; weighted] = [batch, 1, 32 + 128] = 160
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        
        # 4. Final Prediction
        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)), dim=1))
        
        return prediction, hidden, cell, a

    # Thêm vào trong class Decoder
    def forward_with_attention(self, input, hidden, cell, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        
        # Lấy trọng số attention a
        a = self.attention(hidden, encoder_outputs) 
        a_unsqueezed = a.unsqueeze(1)
        
        weighted = torch.bmm(a_unsqueezed, encoder_outputs)
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        
        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)), dim=1))
        
        return prediction, hidden, cell, a

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device, machine_vocab):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.machine_vocab = machine_vocab

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        encoder_outputs, hidden, cell = self.encoder(src)
        input_token = trg[:, 0]
        
        for t in range(1, trg_len):
            # SỬA Ở ĐÂY: Thêm dấu , _ để hứng giá trị thứ 4
            output, hidden, cell, _ = self.decoder(input_token, hidden, cell, encoder_outputs)
            outputs[:, t] = output
            top1 = output.argmax(1)
            input_token = trg[:, t] if random.random() < teacher_forcing_ratio else top1
        return outputs

    def translate_with_attention(self, src_tensor, max_len=12):
        self.eval()
        src_len = src_tensor.shape[1]
        
        with torch.no_grad():
            encoder_outputs, hidden, cell = self.encoder(src_tensor)

        input_token = torch.tensor([0]).to(self.device) # Hoặc index của <SOS>
        predicted_indices = []
        all_attentions = torch.zeros(max_len, src_len).to(self.device)

        for t in range(max_len):
            with torch.no_grad():
                # Hứng đủ 4 giá trị
                output, hidden, cell, a = self.decoder(input_token, hidden, cell, encoder_outputs)
            
            all_attentions[t] = a.squeeze(1)
            input_token = output.argmax(1)
            
            predicted_indices.append(input_token.item())
            if input_token.item() == self.machine_vocab.get('<eot>', 12):
                break
                
        return predicted_indices, all_attentions[:len(predicted_indices), :]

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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(model, iterator, optimizer, criterion, clip, device):
    model.train()
    epoch_loss = 0
    for src, trg in iterator:
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        output = model(src, trg)
        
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
        for src, trg in iterator:
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg, 0) # Tắt teacher forcing
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    return epoch_loss / len(iterator)

def plot_attention_matrix(attention, src_sentence, trg_sentence):
    """
    Hàm vẽ heatmap thể hiện sự tương quan giữa các ký tự đầu vào và đầu ra.
    - attention: Tensor chứa trọng số attention (đã được cắt khớp chiều dài)
    - src_sentence: List các ký tự của câu Human Date
    - trg_sentence: List các ký tự của câu Machine Date dự đoán
    """
    # Chuyển tensor sang numpy để seaborn có thể đọc được
    attn_data = attention.cpu().numpy() if torch.is_tensor(attention) else attention

    plt.figure(figsize=(12, 6))
    
    # Vẽ heatmap với dải màu viridis (vàng là tương quan cao, tím là thấp)
    sns.heatmap(attn_data, 
                xticklabels=src_sentence, 
                yticklabels=trg_sentence, 
                annot=False, 
                cbar=True, 
                cmap='viridis')
    
    plt.xlabel('Chuỗi đầu vào (Human Input)')
    plt.ylabel('Chuỗi dự đoán (Machine Output)')
    plt.title('Sơ đồ tương quan Attention (Alignment)')
    plt.xticks(rotation=0) # Giữ ký tự trục X nằm ngang cho dễ đọc
    plt.show()

def predict_date(model, sentence, human_vocab, machine_vocab, device, max_len=64):
    model.eval()
    
    # 1. Tiền xử lý ký tự
    chars = list(sentence)
    input_indices = [human_vocab.get(char, 19) for char in chars] # 19 là khoảng trắng
    input_tensor = torch.LongTensor(input_indices).unsqueeze(0).to(device)
    
    # 2. Encoder
    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(input_tensor)

    # 3. Giải mã từng bước (Greedy)
    # Token bắt đầu: lấy đại diện là một ký tự bất kỳ để khởi tạo
    input_token = torch.tensor([0]).to(device) 
    
    predicted_indices = []
    attentions = torch.zeros(12, len(chars)) # Để lưu trọng số vẽ sơ đồ (max 12 ký tự máy)

    for t in range(12): # Độ dài machine date cố định ~10-12
        with torch.no_grad():
            # Lấy trọng số attention từ lớp attention của decoder
            # (Lưu ý: Bạn cần sửa Decoder để nó return cả 'a' - attention weights)
            output, hidden, cell, a = model.decoder.forward_with_attention(
                input_token, hidden, cell, encoder_outputs
            )
            
        attentions[t] = a.squeeze(1).cpu()
        input_token = output.argmax(1)
        
        if input_token.item() == machine_vocab.get('<eot>', 12):
            break
        predicted_indices.append(input_token.item())

    # 4. Chuyển đổi ngược lại thành chuỗi
    inv_machine_vocab = {v: k for k, v in machine_vocab.items()}
    prediction = "".join([inv_machine_vocab.get(i, "") for i in predicted_indices])
    
    # 5. Vẽ sơ đồ
    plot_attention(attentions[:len(predicted_indices), :].numpy(), 
                   chars, list(prediction))
    
    return prediction

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Khởi tạo Dataset (Sử dụng class DateDataset đã viết ở turn trước)
    dataset = DateDataset('data.csv', human_vocab, machine_vocab)
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dt, test_dt = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dt, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dt, batch_size=64)

    # 2. Params
    INPUT_DIM = len(human_vocab)
    OUTPUT_DIM = len(machine_vocab)
    ENC_EMB_DIM = 32 # Vì là char-level nên emb_dim nhỏ là đủ
    DEC_EMB_DIM = 32
    HID_DIM = 64     # Ngày tháng đơn giản nên hid_dim không cần quá lớn
    N_LAYERS = 1
    
    attn = Attention(HID_DIM)
    enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, N_LAYERS, 0.1)
    dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, N_LAYERS, 0.1, attn)
    model = Seq2Seq(enc, dec, device, machine_vocab).to(device)

    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss(ignore_index=0) # Giả định index 0 là padding

    # 3. Train loop
    for epoch in range(10):
        train_loss = train(model, train_loader, optimizer, criterion, 1.0, device)
        valid_loss = evaluate(model, test_loader, criterion, device)
        print(f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.3f} | Val Loss: {valid_loss:.3f}')

    # 4. Lưu mô hình và Vocab để dùng sau
    torch.save(model.state_dict(), 'date_model.pt')
    print("Pipeline hoàn tất!")

    # --- PHẦN TÍCH HỢP VẼ ---
    print("\n--- Đang vẽ thử nghiệm sơ đồ tương quan ---")
    
    # 1. Lấy 1 mẫu từ tập test
    src_sample, trg_sample = test_dt[0]
    src_tensor = src_sample.unsqueeze(0).to(device)
    
    # 2. Dịch và lấy attention
    pred_idx, attn_matrix = model.translate_with_attention(src_tensor)
    
    # 3. Chuyển index về ký tự để hiển thị trên trục đồ thị
    inv_human_vocab = {v: k for k, v in human_vocab.items()}
    inv_machine_vocab = {v: k for k, v in machine_vocab.items()}
    
    src_chars = [inv_human_vocab.get(i.item(), '') for i in src_sample if i.item() != 0]
    trg_chars = [inv_machine_vocab.get(i, '') for i in pred_idx]
    
    # Cắt ma trận attention khớp với số lượng ký tự thực tế (bỏ padding)
    attn_matrix = attn_matrix[:, :len(src_chars)]
    
    # 4. Vẽ
    plot_attention_matrix(attn_matrix, src_chars, trg_chars)

if __name__ == "__main__":
    main()