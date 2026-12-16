import Fourier.GridFourier

/-!
# Counting the grouped grid actually executed

The saved shapes determine where the physical intervals begin and end.
The list of dimensions of the grouped rectangles depends only on the
two band addresses. Count all cells, including empty capacity slots,
and charge the moving vertex its full round trip.
-/

namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Layout Contents.Reading
set_option exponentiation.threshold 8192

variable {n b : ℕ}

def dimensions (p : Address b × Address b) : ℕ × ℕ :=
  let j := p.1.2.val
  let k := p.2.2.val
  if j ≤ k then (count b * H j,count b * V (w b) k)
  else (count b * V (w b) j,count b * H k)

theorem dimensions_at (W : Window n b) :
    dimensions (W.task.1.name,W.task.2.name) = (W.runs false,W.runs true) := by
  simp only [dimensions,Window.runs,Window.linesPerSlab,Window.orient,
    Window.side,meeting,Bool.false_eq_true,↓reduceIte,Fin.le_def]
  split <;> rfl

def panels (m : Record n b) :=
  ((itinerary m).map (fun p => (p.1.name,p.2.name))).map dimensions

def fixedPanels (b : ℕ) :=
  ((addresses b).flatMap (fun j => (addresses b).map (fun i => (i,j)))).map dimensions

theorem fixed_panels (m : Record n b) : panels m = fixedPanels b := by
  rw [panels,fixed_order];rfl

theorem panel_count (b : ℕ) : (fixedPanels b).length = (chunks b * t b)^2 := by
  rw [← fixed_panels (n := 0) (Contents.Reading.Bank.blank _),panels,
    List.length_map,List.length_map,count_pairs]

def area (p : ℕ × ℕ) := p.1*p.2

theorem area_le (p : Address b × Address b) :
    area (dimensions p) ≤ (count b)^2 * w b := by
  have scale (x y : ℕ) : area (count b * x,count b * y) = count b ^ 2 * (x*y) := by
    unfold area
    dsimp only
    ring
  unfold dimensions
  dsimp only
  split
  next h => rw [scale];exact Nat.mul_le_mul_left _ (intersections _ h)
  next h =>
    rw [scale,Nat.mul_comm (V _ _)]
    exact Nat.mul_le_mul_left _ (intersections _ (le_of_not_ge h))

def visits (p : ℕ × ℕ) := (cells p.1 p.2).length
def steps (p : ℕ × ℕ) := travel p.1 0 (cells p.1 p.2)
def backSteps (p : ℕ × ℕ) := travel p.1 0 (cells p.1 p.2).reverse

theorem visits_eq (p : ℕ × ℕ) : visits p = area p := cell_count _ _
theorem steps_eq (p : ℕ × ℕ) : steps p = 2 * area p := by
  rw [steps,round_trip,area,Nat.mul_assoc]
theorem back_eq (p : ℕ × ℕ) : backSteps p = 2 * area p := by
  rw [backSteps,reverse_round_trip,area,Nat.mul_assoc]

def volume (b : ℕ) := ((fixedPanels b).map visits).sum

theorem volume_le (b : ℕ) :
    volume b ≤ (chunks b * t b)^2 * ((count b)^2 * w b) := by
  have h : ∀ i ∈ (fixedPanels b).map visits, i ≤ (count b)^2 * w b := by
    intro i hi
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hi
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp hp
    rw [visits_eq]
    exact area_le x
  simpa only [volume,List.length_map,panel_count,smul_eq_mul] using
    List.sum_le_card_nsmul _ _ h

theorem volume_bound (sch : Schedule b) :
    volume b ≤ 36 * M * b * t b ^ 2 * J (t b)^2 := by
  have count_le : count b ≤ 3 * J (t b) := by
    unfold count
    have := sch.t_min
    have := sch.jt
    omega
  calc
    _ ≤ _ := volume_le b
    _ ≤ (2 * M * t b)^2 * ((3 * J (t b))^2 * w b) :=
      Nat.mul_le_mul (Nat.pow_le_pow_left (Nat.mul_le_mul_right _ sch.chunk_count) _)
        (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left count_le _))
    _ = 36 * M * (w b * M) * t b ^ 2 * J (t b)^2 := by ring
    _ ≤ _ := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ sch.chunk))

theorem motion (m : Record n b) :
    ((panels m).map visits).sum = volume b ∧
    ((panels m).map steps).sum = 2 * volume b ∧
    ((panels m).reverse.map backSteps).sum = 2 * volume b := by
  rw [fixed_panels,List.map_reverse,List.sum_reverse]
  refine ⟨rfl,?_⟩
  unfold volume
  induction fixedPanels b with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons,List.sum_cons,steps_eq,back_eq,ih.1,ih.2,visits_eq,Nat.mul_add]
    exact ⟨True.intro,True.intro⟩

theorem per_visit (m : Record n b) (sch : Schedule b) (price : ℕ × ℕ → ℕ) (C : ℕ)
    (cap : ∀ p ∈ fixedPanels b, price p ≤ C * visits p) :
    ((panels m).map price).sum ≤ C * (36 * M * b * t b ^ 2 * J (t b)^2) := by
  rw [fixed_panels]
  refine le_trans ?_ (Nat.mul_le_mul_left C (volume_bound sch))
  clear sch
  unfold volume
  generalize fixedPanels b = ps at cap ⊢
  induction ps with
  | nil => simp
  | cons p ps ih =>
    rw [List.map_cons,List.map_cons,List.sum_cons,List.sum_cons,Nat.mul_add]
    exact Nat.add_le_add (cap p List.mem_cons_self)
      (ih fun u hu => cap u (List.mem_cons_of_mem _ hu))

end Fourier.RectangleSchedule.UnitGrid.Chunks
