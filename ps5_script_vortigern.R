library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)
library(knitr)

# 2.1: Data ----
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train)
mean(y_val)

# The means for both samples are close to 0. This tells us that increases in the levels are usually
# paired with corresponding decreases, so big negatives essentially cancel out big positives when 
# calculating the mean. This in turn shows that the levels do not have a trend. 


# 2.2: Choosing Lambda ----
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# The lasso chooses a lambda of 0.0126, and the ridge chooses a lambda of 0.2868. The validation RMSE
# of both models is higher when lambda is very large or very small. With a very small labmbda there is
# not enough shrinkage and we are just overfitting on the training sample. With a very large lambda, 
# the lasso is only keeping one predictor and shrinking the rest to 0, and the ridge is heavily 
# shrinking every parameter, so in both cases we are not learning enough from our training data. 




# 2.3: Which Variables Does Lasso Select ----
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# The lasso keeps 19 of the 121 series. All the signs of these predictors make sense. USTPU and 
# NDMANEMP directly measure the number of employees in different industries, so a negative association
# makes sense. IPMAT and HOUSTW measure industrial production and new housing builds, which both 
# require additional employment to grow, so negative makes sense here too. CUSR0000SAS being negative 
# is more surprising because according to the philips curve, it should be negative. The positive 
# coefficient could be because as unemployment rises people become less likely to spend on services, 
# decreasing demand which results in a discounted prices, but this is a guess. UNRATE itself is not 
# among the 19 kept. 

# 2.4: Horse Race ----
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

# Each model forecasts each of the 12 months over 30 years, giving a total of 360 for each model, or
# 1080 in total. 

kable(unrate_results, digits = 3, caption = "Next Months Unemployment Horserace")

# The lasso forecasts the best, reducing RMSE by 10% compared to the AR(1) model. 

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# With a p-value of 0.00017, we reject the null hypothesis at any reasonable level, and can say that 
# the difference in forecasting accuracy is statistically significant. 

ggplot(mapping = aes(x = fm_u$date[origins], y = n_kept)) + geom_line()

# The number of predictors in every sample does not stay relatively flat. It starts of at 18, jumps
# up to 24, down to 15, up to 19, then back to 15. It looks like the lassos choice of predictors is
# pretty unstable. 




# 2.5: Sparse vs. Dense ----
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# The ridge performs considerably worse than the lasso for housing starts. Ridge does so much worse 
# here because there is really only one predictor that needs to be emphasized, which is this months 
# value. Since ridge is built for a world where each predictor matters a little and cannot shrink
# predictors to 0, including everything else just adds noise. 

# 3.1: The Data ----

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(elec, aes(x = Temp, y = Peak)) +
  geom_point() +
  xlab("Daily Max Temp, Deg Celsius") + 
  ylab("Peak Half-hourly Demand (GW") +
  ggtitle("Peak Demand vs. Daily Max Temperature")

# Peak demand and daily max temp show a roughly U shaped relationship. Peak demand is highest at the 
# temperature extremes. This is because more people use heating/AC when it is very cold/hot, 
# increasing demand across the grid. 

# 3.2: Tuning Boosting ----
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# The code tests 12 different combinations of tuning parameters, choosing the combination with a 
# depth of 2, learning rate of 0.3, and 100 rounds. Deeper trees tend to do worse than shallow ones
# on this data. 

# 3.3: Horserace ----
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

kable(transform(elec_accuracy(elec_fc), Rank = rank(RMSE)),
      digits = 3, caption = "Horserace of Forecasting Models for Peak Demand")

# The results are similar to what we found in class. The SRW, linear model, and random forest
# place 5th, 4th, and 3rd respectively. However, boosting does slightly better than the quadratic 
# model when forecasting the peaks, which is the opposite of what we saw in class when forecasting 
# the average demand. 

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# In class we learned that trees cannot extrapolate, so tree models will not be able to forecast 
# peaks higher than the max peak observed in the training sample. The quadratic model however can 
# do this, which would be important to a grid operator because underforecasting the peak demand likely 
# has a much higher cost than overforecasting it. 

# 3.4: Feature Engineering with Yesterday's Temp ----
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# Adding this feature improves the RMSE for the quadratic model by nearly 20%, and the RMSE of the 
# boosting model by about 6%. This makes the quadratic model the best overall with an RMSE of 0.272. 
# This demonstrates the importance of knowing your data and using features that build on the 
# reasoning behind the data generating process, rather than just trying to fit a fancy model to 
# data using generalized features. 
















  




