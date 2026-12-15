library(nrlR)
end <- as.integer(format(Sys.Date(), '%Y'))
all <- lapply(2015:end, function(y) {
  message('Fetching ', y)
  x <- fetch_results(seasons=y, league='nrl')
  data.frame(date=x$date,home=x$home_team,away=x$away_team,home_score=x$home_score,away_score=x$away_score)
})
x <- unique(do.call(rbind,all)); x <- x[complete.cases(x),]; stopifnot(nrow(x)>1500)
write.csv(x,'history.csv',row.names=FALSE)
