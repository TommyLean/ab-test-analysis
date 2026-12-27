SELECT a.user_id, a.variant,
       CASE WHEN count(b.user_id) > 0 THEN 1 ELSE 0 END AS converted
FROM assignments a
LEFT JOIN bookings b
  ON a.user_id = b.user_id
 AND b.booked_at >= a.assigned_at
 AND b.booked_at < a.assigned_at + 7 * 86400
GROUP BY a.user_id, a.variant
ORDER BY a.user_id;
