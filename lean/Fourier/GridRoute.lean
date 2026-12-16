import Fourier.GridRectangle

/-!
# A complete grid factored into encounters

The endpoint names of a band can depend on the saved file. The list
of pairs of band identities does not. Concatenating the prescribed
rectangles is a legal path and visits precisely the ordinary grid cells,
each with its original row and column label.
-/

namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Layout
variable {n b i j l u v : ℕ} {α β : Type} {a f z : Frontier}

abbrev Pair (α β : Type) := Span α × Span β

def batch (p : Pair α β) := square p.1.lo p.1.hi p.2.lo p.2.hi

def visit (xs : List (Span α)) (ys : List (Span β)) :=
  ys.flatMap fun y => xs.map fun x => (x,y)

/-- Each rectangle starts with exactly the two required neighboring
bands, with the prefix and suffix specified by the public order. -/
inductive Sweep (n : ℕ) : Frontier → List (Pair α β) → Frontier → Prop
  | nil (a) : Sweep n a [] a
  | step {x : Span α} {y : Span β} {ps : List (Pair α β)} {d}
      (xl : x.lo ≤ x.hi) (xr : x.hi ≤ n) (yl : y.lo ≤ y.hi) (yr : y.hi ≤ n)
      (tail : Sweep n (cut n y.lo y.hi x.hi) ps d) :
      Sweep n (cut n y.lo y.hi x.lo) ((x,y)::ps) d

namespace Sweep

variable {ps qs : List (Pair α β)}

theorem append (h : Sweep n a ps f) (g : Sweep n f qs z) : Sweep n a (ps ++ qs) z := by
  induction h with
  | nil => exact g
  | step p q r s _ ih => exact .step p q r s (ih g)

theorem route (h : Sweep n a ps f) : Route n a (ps.flatMap batch) f := by
  induction h with
  | nil => exact .nil _
  | step p q r _ _ ih => exact (cut_route p q r).append ih

theorem line {xs : List (Span α)} (hx : Tiles i n xs) (y : Span β)
    (yl : y.lo ≤ y.hi) (yr : y.hi ≤ n) :
    Sweep n (cut n y.lo y.hi i) (xs.map fun x => (x,y)) (cut n y.lo y.hi n) := by
  induction hx with
  | nil => exact .nil _
  | cons start stop le tail ih =>
    subst_vars
    exact .step le tail.le yl yr (ih yr)

theorem all {xs : List (Span α)} {ys : List (Span β)} (hx : Tiles 0 n xs)
    (hy : Tiles i n ys) :
    Sweep n (straight n i) (visit xs ys) (straight n n) := by
  induction hy with
  | nil => exact .nil _
  | @cons i j n y ys start stop le tail ih =>
    subst_vars
    have h := line hx y le tail.le
    rw [cut_zero le tail.le,cut_end n le] at h
    exact h.append (ih hx)

end Sweep

theorem stripe_join (hi : i ≤ j) (hj : j ≤ l) (u : ℕ) :
    stripe i j u ++ stripe j l u = stripe i l u := by
  have he := List.range'_append_1 (s := i) (m := j-i) (n := l-j)
  rw [show i+(j-i) = j by omega,show j-i+(l-j) = l-i by omega] at he
  simp only [stripe,← he,List.map_append]

theorem square_join (hi : i ≤ j) (hj : j ≤ l) (u v : ℕ) :
    (square i j u v ++ square j l u v).Perm (square i l u v) := by
  unfold square
  refine (List.flatMap_append_perm _ _ _).trans ?_
  simp only [stripe_join hi hj,List.Perm.refl]

theorem line_perm {xs : List (Span α)} (hx : Tiles i j xs) (y : Span β) :
    ((xs.map fun x => (x,y)).flatMap batch).Perm (square i j y.lo y.hi) := by
  induction hx with
  | nil => simp [square,stripe]
  | cons start stop le tail ih =>
    subst_vars
    exact (ih.append_left _).trans (square_join le tail.le _ _)

theorem vertical_join (hi : i ≤ j) (hj : j ≤ l) (u v : ℕ) :
    square u v i j ++ square u v j l = square u v i l := by
  have he := List.range'_append_1 (s := i) (m := j-i) (n := l-j)
  rw [show i+(j-i) = j by omega,show j-i+(l-j) = l-i by omega] at he
  simp only [square,← he,List.flatMap_append]

theorem visit_perm {xs : List (Span α)} {ys : List (Span β)}
    (hx : Tiles u v xs) (hy : Tiles i j ys) :
    ((visit xs ys).flatMap batch).Perm (square u v i j) := by
  induction hy with
  | nil => simp [visit,square]
  | @cons i j l y ys start stop le tail ih =>
    subst_vars
    rw [visit,List.flatMap_cons,List.flatMap_append,← vertical_join le tail.le]
    exact (line_perm hx y).append ih

noncomputable section
open scoped Classical

def itinerary (m : Record n b) := visit (partitions m false) (partitions m true)

theorem complete (sch : Schedule b) (small : n ≤ b) (m : Record n b) :
    Sweep n (initial n n) (itinerary m) (finalPath n n) := by
  have h := Sweep.all (covers sch small m false) (covers sch small m true)
  have init : straight n 0 = initial n n := by
    simp [straight,initial,rowList_zero,colList_zero,cols]
  have last : straight n n = finalPath n n := by
    rw [straight,colList_zero,rowList_zero]
    simp [colList,finalPath]
  rwa [init,last] at h

theorem rearranged (sch : Schedule b) (small : n ≤ b) (m : Record n b) :
    (cells n n).Perm ((itinerary m).flatMap batch) := by
  have h := (visit_perm (covers sch small m false) (covers sch small m true)).symm
  have st : stripe 0 n = column n := by funext j; simp [stripe,column,List.range_eq_range']
  simpa only [square,Nat.sub_zero,← List.range_eq_range',cells,st] using h

theorem count_pairs (m : Record n b) :
    (itinerary m).length = (chunks b * t b)^2 := by
  simp [itinerary,visit,List.length_flatMap,partition_length,pow_two]

theorem fixed_order (m : Record n b) :
    (itinerary m).map (fun p => (p.1.name,p.2.name)) =
      (addresses b).flatMap (fun j => (addresses b).map (fun i => (i,j))) := by
  conv_rhs =>
    rw [← names m true]
  conv_rhs =>
    arg 1
    ext j
    rw [names,← names m false]
  simp [itinerary,visit,List.map_flatMap,List.flatMap_map,Function.comp_def]

end

end Fourier.RectangleSchedule.UnitGrid.Chunks
