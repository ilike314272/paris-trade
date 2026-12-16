/*==============================================================*/
/*   SAS Pairs Trading with Alpha Vantage API                  */
/*   (2025-10-21)                                              */
/*==============================================================*/

%let ALPHA_VANTAGE_KEY = YOUR_API_KEY_HERE;

/*--------------------------------------------------------------*/
/* Alpha Vantage Data Import Macro                             */
/*--------------------------------------------------------------*/
%macro import_alphavantage_data(ticker=, out=, outputsize=full);
    
    /* Build Alpha Vantage URL */
    %let url = https://www.alphavantage.co/query;
    %let url = &url?function=TIME_SERIES_DAILY_ADJUSTED;
    %let url = &url%str(&)symbol=&ticker;
    %let url = &url%str(&)outputsize=&outputsize;
    %let url = &url%str(&)apikey=&ALPHA_VANTAGE_KEY;
    
    /* Download JSON data */
    filename avdata temp;
    
    proc http
        url="&url"
        method="GET"
        out=avdata;
    run;
    
    /* Parse JSON using PROC JSON */
    libname avjson json fileref=avdata;
    
    /* Extract time series data */
    data _temp_av;
        set avjson.time_series_daily_adjusted;
        Date_Char = substr(ordinal_time_series_daily_adjusted, 1, 10);
        Date = input(Date_Char, yymmdd10.);
        format Date date9.;
        
        Price = var5_adjusted_close;
        
        keep Date Price;
    run;
    
    /* Sort by date */
    proc sort data=_temp_av; by Date; run;
    
    /* Calculate percent change */
    data &out;
        set _temp_av;
        
        retain prev_price;
        if _n_ = 1 then do;
            Pct_Change = 0;
            prev_price = Price;
        end;
        else do;
            if prev_price > 0 then
                Pct_Change = ((Price - prev_price) / prev_price) * 100;
            else
                Pct_Change = 0;
            prev_price = Price;
        end;
        
        Ticker = "&ticker";
        
        keep Date Ticker Price Pct_Change;
        
        if _n_ > 1;
    run;
    
    filename avdata clear;
    libname avjson clear;
    
    proc datasets library=work nolist;
        delete _temp_av;
    run;
    quit;
    
    %put NOTE: Successfully imported &ticker data from Alpha Vantage;
    
%mend import_alphavantage_data;

/*--------------------------------------------------------------*/
/* Alternative: Import from CSV Files (Manual Download)        */
/*--------------------------------------------------------------*/
%macro import_from_csv(ticker=, filepath=, out=);
    
    /* Import CSV from Yahoo Finance manual download */
    proc import 
        datafile="&filepath"
        out=_temp_csv
        dbms=csv
        replace;
        getnames=yes;
        guessingrows=max;
    run;
    
    /* Process data */
    data &out;
        set _temp_csv;
        
        /* Parse date */
        Date = input(Date, yymmdd10.);
        format Date date9.;
        
        /* Use adjusted close */
        Price = Adj_Close;
        
        /* Calculate percent change */
        retain prev_price;
        if _n_ = 1 then do;
            Pct_Change = 0;
            prev_price = Price;
        end;
        else do;
            if prev_price > 0 then
                Pct_Change = ((Price - prev_price) / prev_price) * 100;
            else
                Pct_Change = 0;
            prev_price = Price;
        end;
        
        Ticker = "&ticker";
        
        keep Date Ticker Price Pct_Change;
        
        if _n_ > 1;
    run;
    
    proc datasets library=work nolist;
        delete _temp_csv;
    run;
    quit;
    
    %put NOTE: Successfully imported &ticker from CSV;
    
%mend import_from_csv;

/*--------------------------------------------------------------*/
/* Alternative: yFinance via Python (if available)             */
/*--------------------------------------------------------------*/
%macro import_yfinance_python(ticker=, start_date=, end_date=, out=);
    
    /* This requires SAS/IML with Python integration */
    proc python;
    submit;
    
import yfinance as yf
import pandas as pd
from datetime import datetime

# Download data
ticker = "&ticker"
start = "&start_date"  # Format: YYYY-MM-DD
end = "&end_date"      # Format: YYYY-MM-DD

df = yf.download(ticker, start=start, end=end, progress=False)
df = df.reset_index()

# Calculate returns
df['Pct_Change'] = df['Adj Close'].pct_change() * 100
df = df[['Date', 'Adj Close', 'Pct_Change']].iloc[1:]  # Skip first row
df.columns = ['Date', 'Price', 'Pct_Change']
df['Ticker'] = ticker

# Export to SAS dataset
SAS.df2sd(df, "&out")

    endsubmit;
    quit;
    
    %put NOTE: Successfully imported &ticker via yfinance;
    
%mend import_yfinance_python;

/*--------------------------------------------------------------*/
/* Import Multiple Tickers (Alpha Vantage)                     */
/*--------------------------------------------------------------*/
%macro import_multiple_tickers_av(tickers=, out=all_tickers);
    
    %let ticker_count = %sysfunc(countw(&tickers, %str( )));
    %put NOTE: Importing &ticker_count tickers: &tickers;
    %put NOTE: Using Alpha Vantage API (free tier: 5 calls/min);
    
    /* Import first ticker */
    %let ticker1 = %scan(&tickers, 1, %str( ));
    %import_alphavantage_data(ticker=&ticker1, out=_ticker1);
    
    data &out;
        set _ticker1;
        rename Pct_Change = &ticker1._PC;
        drop Ticker;
    run;
    
    /* Import remaining tickers with rate limiting */
    %do i = 2 %to &ticker_count;
        %let ticker_i = %scan(&tickers, &i, %str( ));
        
        /* Wait 12 seconds to respect API rate limit (5 calls/min) */
        data _null_;
            call sleep(12, 1);
        run;
        
        %import_alphavantage_data(ticker=&ticker_i, out=_ticker&i);
        
        proc sql;
            create table &out as
            select a.*, b.Pct_Change as &ticker_i._PC
            from &out as a
            left join _ticker&i as b
            on a.Date = b.Date;
        quit;
        
        proc datasets library=work nolist;
            delete _ticker&i;
        run;
        quit;
    %end;
    
    /* Clean up */
    proc sort data=&out; by Date; run;
    
    data &out;
        set &out;
        if cmiss(of _numeric_) = 0;
    run;
    
    %put NOTE: Successfully merged all ticker data;
    
    proc datasets library=work nolist;
        delete _ticker1;
    run;
    quit;
    
%mend import_multiple_tickers_av;

/*--------------------------------------------------------------*/
/* Import Multiple Tickers from CSV Files                      */
/*--------------------------------------------------------------*/
%macro import_multiple_from_csv(out=all_tickers);
    
    /* Manually download CSV files from Yahoo Finance:
       1. Go to finance.yahoo.com
       2. Search for each ticker
       3. Go to "Historical Data" tab
       4. Select date range
       5. Click "Download" to get CSV
       6. Save files as AAPL.csv, MSFT.csv, GOOG.csv
    */
    
    %let csv_path = /your/path/to/csv/files/;
    
    %import_from_csv(ticker=AAPL, filepath=&csv_path.AAPL.csv, out=_ticker1);
    %import_from_csv(ticker=MSFT, filepath=&csv_path.MSFT.csv, out=_ticker2);
    %import_from_csv(ticker=GOOG, filepath=&csv_path.GOOG.csv, out=_ticker3);
    
    /* Merge datasets */
    proc sql;
        create table &out as
        select 
            coalesce(a.Date, b.Date, c.Date) as Date,
            a.Pct_Change as AAPL_PC,
            b.Pct_Change as MSFT_PC,
            c.Pct_Change as GOOG_PC
        from _ticker1 as a
        full join _ticker2 as b on a.Date = b.Date
        full join _ticker3 as c on a.Date = c.Date
        where calculated AAPL_PC is not null 
          and calculated MSFT_PC is not null
          and calculated GOOG_PC is not null;
    quit;
    
    proc sort data=&out; by Date; run;
    
    proc datasets library=work nolist;
        delete _ticker1 _ticker2 _ticker3;
    run;
    quit;
    
    %put NOTE: Successfully merged all CSV data;
    
%mend import_multiple_from_csv;

/*--------------------------------------------------------------*/
/* Statistical Tests (keeping all from original)              */
/*--------------------------------------------------------------*/
%macro adf_test(data=, var=, out=adf_results, threshold=0.05);
    proc arima data=&data;
        identify var=&var stationarity=(adf=(1));
        ods output StationarityTests=&out;
    run;
    quit;
    
    data &out;
        set &out;
        where Type = 'Zero Mean';
        TestName = 'ADF';
        Passed = (PValue < &threshold);
        format PValue pvalue6.4;
        keep TestName Rho PValue Passed;
    run;
    
    title "Augmented Dickey-Fuller Test Results";
    proc print data=&out noobs;
        var TestName Rho PValue Passed;
    run;
%mend adf_test;

%macro kpss_test(data=, var=, out=kpss_results, threshold=0.05);
    proc iml;
        use &data;
        read all var {&var} into y;
        close &data;
        
        y = y[loc(^(y = .))];
        n = nrow(y);
        
        y_mean = mean(y);
        e = y - y_mean;
        s = cusum(e);
        s2 = ssq(e) / n;
        lm = (s` * s) / (n##2 * s2);
        
        if lm < 0.347 then p_value = 0.10;
        else if lm < 0.463 then p_value = 0.075;
        else if lm < 0.574 then p_value = 0.05;
        else if lm < 0.739 then p_value = 0.025;
        else p_value = 0.01;
        
        passed = (p_value > &threshold);
        
        create &out var {lm p_value passed};
        append;
        close &out;
    quit;
    
    data &out;
        set &out;
        TestName = 'KPSS';
        LM = lm;
        PValue = p_value;
        Passed = (passed = 1);
        format PValue pvalue6.4 LM 8.4;
        keep TestName LM PValue Passed;
    run;
    
    title "KPSS Test Results";
    proc print data=&out noobs;
        var TestName LM PValue Passed;
    run;
%mend kpss_test;

%macro engle_granger_test(data=, y=, x=, out=eg_results, threshold=0.05);
    proc reg data=&data outest=_eg_params noprint;
        model &y = &x;
        output out=_eg_resid r=residual;
    run;
    quit;
    
    proc arima data=_eg_resid;
        identify var=residual stationarity=(adf=(1));
        ods output StationarityTests=_eg_stat;
    run;
    quit;
    
    data &out;
        set _eg_stat;
        where Type = 'Zero Mean';
        TestName = 'Engle-Granger';
        Statistic = Rho;
        Passed = (PValue < &threshold);
        format PValue pvalue6.4;
        keep TestName Statistic PValue Passed;
    run;
    
    proc datasets library=work nolist;
        delete _eg_params _eg_resid _eg_stat;
    run;
    quit;
    
    title "Engle-Granger Cointegration Test";
    proc print data=&out noobs;
        var TestName Statistic PValue Passed;
    run;
%mend engle_granger_test;

%macro variance_ratio_test(data=, var=, lag=2, out=vr_results, threshold=0.05);
    proc iml;
        use &data;
        read all var {&var} into x;
        close &data;
        
        x = x[loc(^(x = .))];
        n = nrow(x);
        
        mu = mean(x);
        var1 = var(x);
        
        x_lag = x[(1+&lag):n] - x[1:(n-&lag)];
        varq = var(x_lag) / &lag;
        vr = varq / var1;
        
        se = sqrt(2 * (2*&lag - 1) * (&lag - 1) / (3*&lag*n));
        z_stat = (vr - 1) / se;
        p_value = 2 * (1 - probnorm(abs(z_stat)));
        
        passed = (abs(vr - 1) < 0.5) & (p_value < &threshold);
        
        create &out var {vr z_stat p_value passed};
        append;
        close &out;
    quit;
    
    data &out;
        set &out;
        TestName = 'Variance Ratio';
        VarianceRatio = vr;
        ZStatistic = z_stat;
        PValue = p_value;
        Passed = (passed = 1);
        format PValue pvalue6.4 VarianceRatio ZStatistic 8.4;
        keep TestName VarianceRatio ZStatistic PValue Passed;
    run;
    
    title "Variance Ratio Test (Lag=&lag)";
    proc print data=&out noobs;
    run;
%mend variance_ratio_test;

%macro kalman_filter(data=, y=, x=, out=kalman_results);
    proc iml;
        use &data;
        read all var {&y} into y_obs;
        read all var {&x} into x_obs;
        read all var {Date} into dates;
        close &data;
        
        idx = loc((y_obs ^= .) & (x_obs ^= .));
        y_obs = y_obs[idx];
        x_obs = x_obs[idx];
        dates = dates[idx];
        
        n = nrow(y_obs);
        delta = 1e-4;
        
        state = {0, 1};
        P = I(2);
        R = 1;
        
        hedge_ratios = j(n, 1, .);
        spreads = j(n, 1, .);
        z_scores = j(n, 1, .);
        
        do t = 1 to n;
            state_pred = state;
            P_pred = P + delta * I(2);
            
            H = 1 || x_obs[t];
            y_pred = H * state_pred;
            
            innovation = y_obs[t] - y_pred;
            S = H * P_pred * H` + R;
            
            K = P_pred * H` / S;
            
            state = state_pred + K * innovation;
            P = P_pred - K * H * P_pred;
            
            hedge_ratios[t] = state[2];
            spreads[t] = y_obs[t] - state[1] - state[2] * x_obs[t];
        end;
        
        window = 30;
        do t = 1 to n;
            start_idx = max(1, t - window + 1);
            window_spreads = spreads[start_idx:t];
            spread_mean = mean(window_spreads);
            spread_std = std(window_spreads);
            if spread_std > 0 then
                z_scores[t] = (spreads[t] - spread_mean) / spread_std;
            else
                z_scores[t] = 0;
        end;
        
        create &out var {dates spreads z_scores hedge_ratios};
        append;
        close &out;
    quit;
    
    data &out;
        set &out;
        Date = dates;
        Spread = spreads;
        ZScore = z_scores;
        HedgeRatio = hedge_ratios;
        format Date date9. Spread ZScore HedgeRatio 10.4;
        drop dates spreads z_scores hedge_ratios;
    run;
%mend kalman_filter;

%macro garch_var(data=, var=, out=garch_results);
    %local has_data;
    proc sql noprint;
        select count(*) into :has_data trimmed from &data 
        where &var is not missing and &var ^= 0;
    quit;
    
    %if &has_data < 50 %then %do;
        %put WARNING: Insufficient data for GARCH (&has_data obs);
        data &out;
            length Metric $30;
            Metric = 'GARCH Not Estimated';
            Value = .;
            output;
            format Value 10.6;
        run;
        
        title "GARCH(1,1) Volatility and Value at Risk";
        proc print data=&out noobs;
            var Metric Value;
        run;
        %return;
    %end;
    
    data _garch_input;
        set &data;
        time_id = _n_;
        spread_val = &var;
        if spread_val ^= . and spread_val ^= 0;
        keep time_id spread_val Date;
    run;
    
    proc autoreg data=_garch_input;
        model spread_val = / garch=(q=1, p=1) method=ml;
        output out=_garch_fit cev=conditional_var residual=resid;
    run;
    quit;
    
    %local last_vol;
    %let last_vol = 0;
    
    data _null_;
        set _garch_fit end=last;
        if last and conditional_var > 0 then do;
            call symputx('last_vol', sqrt(conditional_var));
        end;
    run;
    
    data &out;
        length Metric $30;
        %if %sysevalf(&last_vol > 0) %then %do;
            Metric = 'Conditional Volatility';
            Value = &last_vol;
            output;
            Metric = 'VaR 95% (1-day)';
            Value = -1.645 * &last_vol;
            output;
            Metric = 'VaR 99% (1-day)';
            Value = -2.326 * &last_vol;
            output;
        %end;
        %else %do;
            Metric = 'GARCH Estimation Failed';
            Value = .;
            output;
        %end;
        format Value 10.6;
    run;
    
    title "GARCH(1,1) Volatility and Value at Risk";
    proc print data=&out noobs;
        var Metric Value;
    run;
    
    proc datasets library=work nolist;
        delete _garch_fit _garch_input;
    run;
    quit;
%mend garch_var;

%macro analyze_pair(data=, asset1=, asset2=, 
                    adf_thresh=0.05, kpss_thresh=0.05, 
                    eg_thresh=0.05, vr_thresh=0.05);
    
    proc sort data=&data; by Date; run;
    
    data _pair_data;
        set &data;
        where &asset1 ne . and &asset2 ne .;
        Spread = &asset1 - &asset2;
    run;
    
    %local nobs;
    proc sql noprint;
        select count(*) into :nobs trimmed from _pair_data;
    quit;
    
    %if &nobs < 30 %then %do;
        %put WARNING: Insufficient data (&nobs obs) for &asset1 vs &asset2;
        %return;
    %end;
    
    %put NOTE: Analyzing &asset1 vs &asset2 with &nobs observations;
    
    ods pdf file="pair_analysis_&asset1._&asset2..pdf" style=Journal;
    ods graphics on / width=8in height=6in;
    
    title1 "Pairs Trading Statistical Analysis - Real Market Data";
    title2 "&asset1 vs &asset2";
    title3 "Data Points: &nobs";
    
    %adf_test(data=_pair_data, var=Spread, out=_adf, threshold=&adf_thresh);
    %kpss_test(data=_pair_data, var=Spread, out=_kpss, threshold=&kpss_thresh);
    %engle_granger_test(data=_pair_data, y=&asset1, x=&asset2, out=_eg, threshold=&eg_thresh);
    %variance_ratio_test(data=_pair_data, var=Spread, lag=2, out=_vr, threshold=&vr_thresh);
    
    data test_summary;
        set _adf(rename=(PValue=PValue_ADF Passed=Passed_ADF))
            _kpss(rename=(PValue=PValue_KPSS Passed=Passed_KPSS))
            _eg(rename=(PValue=PValue_EG Passed=Passed_EG))
            _vr(rename=(PValue=PValue_VR Passed=Passed_VR));
    run;
    
    title "Statistical Test Summary";
    proc print data=test_summary noobs;
    run;
    
    title "Asset Return Paths";
    proc sgplot data=_pair_data;
        series x=Date y=&asset1 / lineattrs=(color=dodgerblue thickness=2) 
                                  legendlabel="&asset1";
        series x=Date y=&asset2 / lineattrs=(color=coral thickness=2) 
                                  legendlabel="&asset2";
        xaxis label="Date" grid;
        yaxis label="Daily Return (%)" grid;
        keylegend / location=inside position=topleft;
    run;
    
    %kalman_filter(data=_pair_data, y=&asset1, x=&asset2, out=_kalman);
    
    title "Z-Score Trading Signals";
    proc sgplot data=_kalman;
        band x=Date lower=2 upper=10 / fillattrs=(color=lightred transparency=0.7) 
             legendlabel="Overbought" nooutline;
        band x=Date lower=-10 upper=-2 / fillattrs=(color=lightgreen transparency=0.7) 
             legendlabel="Oversold" nooutline;
        series x=Date y=ZScore / lineattrs=(color=darkblue thickness=2) 
                                legendlabel="Z-Score";
        refline 2 / axis=y lineattrs=(color=red thickness=2 pattern=dash);
        refline -2 / axis=y lineattrs=(color=green thickness=2 pattern=dash);
        refline 0 / axis=y lineattrs=(color=gray pattern=dot);
        xaxis label="Date" grid;
        yaxis label="Z-Score" grid values=(-4 to 4 by 1);
        keylegend / location=inside position=topright;
    run;
    
    %garch_var(data=_kalman, var=Spread, out=_garch_metrics);
    
    ods pdf close;
    
    proc datasets library=work nolist;
        delete _pair_data _adf _kpss _eg _vr _kalman _garch_metrics;
    run;
    quit;
    
%mend analyze_pair;