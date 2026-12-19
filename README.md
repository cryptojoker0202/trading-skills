# trading-skills

Forex, kripto, emtia, hisse ve vadeli işlemler için Claude Code skill seti (45 skill).
Skill'ler `.claude/skills/` altında. Bu repo bir oturumda açıldığında Claude onları otomatik yükler.

## Kaynaklar (hepsi açık kaynak, orijinal lisanslarıyla)
- [tradermonty/claude-trading-skills](https://github.com/tradermonty/claude-trading-skills) (MIT): makro, COT, vadeli işlem, hisse, risk disiplini, trade günlüğü
- [agiprolabs/claude-trading-skills](https://github.com/agiprolabs/claude-trading-skills): kripto verisi, quant, backtest, risk
- [himself65/finance-skills](https://github.com/himself65/finance-skills) (MIT): yfinance, earnings, opsiyon payoff

## Kurulum
```bash
pip install -r requirements.txt
```

## API anahtarları (isteğe bağlı)
- `FMP_API_KEY`: cot-contrarian-detector, economic-calendar-fetcher ve bazı hisse analizleri
- `FXMACRODATA_API_KEY`: fxmacrodata-calendar
- Yahoo Finance, CoinGecko ve DefiLlama anahtar istemez.

Bu skill'ler yatırım tavsiyesi vermez. Hiçbiri kendi başına emir göndermez.
