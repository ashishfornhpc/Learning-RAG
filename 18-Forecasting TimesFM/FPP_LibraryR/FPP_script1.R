
library(fpp3, )

y <- data.frame(
  Year = 2015:2019,
  Observation = c(123, 39, 78, 52, 110)
)

y <- tsibble(y, index=Year)

melsyd_economy <- ansett |>
  filter(Airports == "MEL-SYD", Class == "Economy") |>
  mutate(Passengers = Passengers/1000)

vic_elec |> gg_season(Demand, period = "day") 
vic_elec |> gg_subseries(Demand, period = "week") 

visitors <- tourism |>
  group_by(State) |>
  summarise(Trips = sum(Trips))

us_retail_employment <- us_employment |>
  filter(year(Month) >= 2017, Title == "Retail Trade") |>
  select(-Series_ID)

us_retail_employment |>
  model(
    STL(Employed ~ trend(window = 13) +
          season(window = 13),
        robust = TRUE),) |>
  components() |>
  autoplot()



fc <- prices |>
  filter(!is.na(eggs)) |>
  model(RW(log(eggs) ~ drift())) |>
  forecast(h = 50) |>
  mutate(.median = median(eggs))
fc |>
  autoplot(prices |> filter(!is.na(eggs)), level = 80) +
  geom_line(aes(y = .median), data = fc, linetype = 2, col = "red") +
  labs(title = "Annual egg prices",
       y = "$US (in cents adjusted for inflation) ")


us_retail_employment <- us_employment |>
  filter(year(Month) >= 1990, Title == "Retail Trade")
dcmp <- us_retail_employment |>
  model(STL(Employed ~ trend(window = 7), robust = TRUE)) |>
  components() |>
  select(-.model)
dcmp |>
  model(NAIVE(season_adjust)) |>
  forecast() |>
  autoplot(dcmp) +
  labs(y = "Number of people",
       title = "US retail employment")


dcmp |> select(season_adjust) |> autoplot()

fit_dcmp <- us_retail_employment |>
model(stlf = decomposition_model(
  STL(Employed ~ trend(window = 7), robust = TRUE),
    NAIVE(season_adjust)
  ))
fit_dcmp |>
  forecast() |>
  autoplot(us_retail_employment)+
  labs(y = "Number of people",
       title = "US retail employment")

insurance |>  tail()

new_data(insurance, 20)

tourism_states <- tourism |>
  aggregate_key(State, Trips = sum(Trips))

fcasts_state <- tourism_states |>
  filter(!is_aggregated(State)) |>
  model(ets = ETS(Trips)) |>
  forecast()

fcasts_national <- fcasts_state |>
  summarise(value = sum(Trips), .mean = mean(value))

check <- tourism_states |>
  model(ets = ETS(Trips)) |>
  reconcile(bu = bottom_up(ets)) |>
  forecast()




