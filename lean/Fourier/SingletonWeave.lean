import Fourier.SingletonJunction

/-!
# Constructing the intersection walks from geometric frontiers

A boundary is a shuffle of the downward row names and increasing
column names. Its two exterior pieces can be stably sorted in opposite
directions. This constructs both routes and their distinct cell lists.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge

variable {n b r u v : ℕ} {p q a d : Frontier}

def rowList (b r : ℕ) := ((List.range' b (r-b)).map row).reverse
def colList (u v : ℕ) := (List.range' u (v-u)).map col

inductive Weave : ℕ → ℕ → ℕ → ℕ → Frontier → Prop
  | nil (b u) : Weave b b u u []
  | byRow {b r u v t} (h : b ≤ r) (tail : Weave b r u v t) :
      Weave b (r+1) u v (row r :: t)
  | byCol {b r u v t} (h : u < v) (tail : Weave b r (u+1) v t) :
      Weave b r u v (col u :: t)

namespace Weave

theorem bounds (h : Weave b r u v a) : b ≤ r ∧ u ≤ v := by
  induction h <;> omega

end Weave
theorem rowList_step (h : b ≤ r) : rowList b (r+1) = row r :: rowList b r := by
  simp [rowList,show r+1-b = r-b+1 by omega,List.range'_1_concat,Nat.add_sub_of_le h]

theorem colList_step (h : u < v) : colList u v = col u :: colList (u+1) v := by
  rw [colList,show v-u = v-(u+1)+1 by omega,List.range'_succ]
  rfl

theorem rowList_join {i : ℕ} (h : b ≤ i) (l : i ≤ r) :
    rowList i r ++ rowList b i = rowList b r := by
  have he := List.range'_append_1 (s := b) (m := i-b) (n := r-i)
  rw [show b+(i-b) = i by omega,show i-b+(r-i) = r-b by omega] at he
  simp only [rowList,← he,List.map_append,List.reverse_append]

theorem rowList_zero (r : ℕ) : rowList 0 r = rows r := by simp [rowList,rows,List.range_eq_range']
theorem colList_zero (u : ℕ) : colList 0 u = cols u := by simp [colList,cols,List.range_eq_range']

def InRect (b r u v : ℕ) (c : Cell) : Prop :=
  b ≤ c.1 ∧ c.1 < r ∧ u ≤ c.2 ∧ c.2 < v

def Swept (n b r u v : ℕ) (a d : Frontier) : Prop :=
  ∃ cs, Route n a cs d ∧ cs.Nodup ∧ ∀ c ∈ cs, InRect b r u v c

namespace Swept

theorem nil (n b r u v : ℕ) (a : Frontier) : Swept n b r u v a a :=
  ⟨[],.nil _,by simp,by simp⟩

theorem mono {b' r' u' v' : ℕ} (h : Swept n b r u v a d)
    (e : ∀ c, InRect b r u v c → InRect b' r' u' v' c) : Swept n b' r' u' v' a d := by
  obtain ⟨cs,t,nd,mem⟩ := h
  exact ⟨cs,t,nd,fun c hc => e c (mem c hc)⟩

theorem join {b₁ r₁ u₁ v₁ b₂ r₂ u₂ v₂ : ℕ} {m : Frontier}
    (h : Swept n b₁ r₁ u₁ v₁ a m) (l : Swept n b₂ r₂ u₂ v₂ m d)
    (e : ∀ c, InRect b₁ r₁ u₁ v₁ c ∨ InRect b₂ r₂ u₂ v₂ c → InRect b r u v c)
    (dis : ∀ c, InRect b₁ r₁ u₁ v₁ c → ¬ InRect b₂ r₂ u₂ v₂ c) : Swept n b r u v a d := by
  obtain ⟨cs,w,hc,mc⟩ := h
  obtain ⟨ds,y,hd,md⟩ := l
  refine ⟨cs ++ ds,w.append y,List.nodup_append.mpr ⟨hc,hd,?_⟩,?_⟩
  · rintro c hc _ hd rfl
    exact dis _ (mc _ hc) (md _ hd)
  · intro c h
    exact e _ ((List.mem_append.mp h).imp (mc c) (md c))

theorem cross (p q : Frontier) (hr : r < n) (len : p.length = n-(r+1)+u) :
    Swept n r (r+1) u (u+1) (p ++ row r :: col u :: q) (p ++ col u :: row r :: q) := by
  have s : Adjacent n (r,u) (p ++ row r :: col u :: q) (p ++ col u :: row r :: q) :=
    ⟨p,q,by simp only [vertex];omega,rfl,rfl⟩
  exact ⟨[(r,u)],.cons s (.nil _),by simp,by simp [InRect]⟩

theorem passRow (p q : Frontier) (hr : r < n) (hu : u ≤ v)
    (len : p.length = n-(r+1)+u) :
    Swept n r (r+1) u v (p ++ row r :: (colList u v ++ q))
      (p ++ colList u v ++ row r :: q) := by
  induction hu using Nat.decreasingInduction generalizing p with
  | self =>
    simp only [colList,Nat.sub_self,List.range'_zero,List.map_nil,List.nil_append,List.append_nil]
    exact nil _ _ _ _ _ _
  | of_succ i hi ih =>
    have h := cross (u := i) p (colList (i+1) v ++ q) hr len
    have t := ih (p ++ [col i]) (by simp;omega)
    rw [colList_step hi]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h t ⊢
    exact h.join t (by unfold InRect;intros;omega) (by unfold InRect;intros;omega)

theorem passCol (p q : Frontier) (hr : r ≤ n) (hb : b ≤ r)
    (len : p.length = n-r+u) :
    Swept n b r u (u+1) (p ++ rowList b r ++ col u :: q)
      (p ++ col u :: (rowList b r ++ q)) := by
  induction r,hb using Nat.le_induction generalizing p with
  | base =>
    simp [rowList]
    exact nil _ _ _ _ _ _
  | succ i hi ih =>
    have h := ih (p ++ [row i]) (by omega) (by simp;omega)
    have t := cross (u := u) p (rowList b i ++ q) hr len
    rw [rowList_step hi]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h t ⊢
    exact h.join t (by unfold InRect;intros;omega) (by unfold InRect;intros;omega)

end Swept

namespace Weave

theorem finish (w : Weave b r u v a) (p q : Frontier) (hr : r ≤ n)
    (len : p.length = n-r+u) :
    Swept n b r u v (p ++ a ++ q) (p ++ colList u v ++ rowList b r ++ q) := by
  induction w generalizing p with
  | nil =>
    simp [rowList,colList]
    exact Swept.nil _ _ _ _ _ _
  | @byRow r u v a le w ih =>
    have h := ih (p ++ [row r]) (by omega) (by simp;omega)
    have t := Swept.passRow p (rowList b r ++ q) hr w.bounds.2 len
    rw [rowList_step le]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h t ⊢
    exact h.join t (by unfold InRect;intros;omega) (by unfold InRect;intros;omega)
  | @byCol r u v a lt w ih =>
    have h := ih (p ++ [col u]) hr (by simp;omega)
    rw [colList_step lt]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h ⊢
    exact h.mono (by unfold InRect;intros;omega)

theorem start (w : Weave b r u v a) (p q : Frontier) (hr : r ≤ n)
    (len : p.length = n-r+u) :
    Swept n b r u v (p ++ rowList b r ++ colList u v ++ q) (p ++ a ++ q) := by
  induction w generalizing p with
  | nil =>
    simp [rowList,colList]
    exact Swept.nil _ _ _ _ _ _
  | @byRow r u v a le w ih =>
    have h := ih (p ++ [row r]) (by omega) (by simp;omega)
    rw [rowList_step le]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h ⊢
    exact h.mono (by unfold InRect;intros;omega)
  | @byCol r u v a lt w ih =>
    have h := Swept.passCol p (colList (u+1) v ++ q) hr w.bounds.1 len
    have t := ih (p ++ [col u]) hr (by simp;omega)
    rw [colList_step lt]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h t ⊢
    exact h.join t (by unfold InRect;intros;omega) (by unfold InRect;intros;omega)

theorem size (w : Weave b r u v a) : a.length = r-b+(v-u) := by
  induction w with
  | nil => simp
  | byRow h _ ih => rw [List.length_cons,ih];omega
  | byCol h _ ih => rw [List.length_cons,ih];omega

/-- A weave is exactly a shuffle of the two prescribed lists of edge
names, without a traversal or sorting witness in the hypotheses. -/
theorem of_names (hr : b ≤ r) (hu : u ≤ v)
    (hl : a.filterMap rowName = (List.range' b (r-b)).reverse)
    (hc : a.filterMap colName = List.range' u (v-u)) : Weave b r u v a := by
  induction a generalizing r u with
  | nil =>
    have hi := congrArg List.length hl
    have hj := congrArg List.length hc
    simp only [List.filterMap_nil,List.length_nil,List.length_reverse,List.length_range'] at hi hj
    obtain rfl : r = b := by omega
    obtain rfl : u = v := by omega
    exact .nil _ _
  | cons x t ih =>
    cases x with
    | row i =>
      simp only [List.filterMap_cons,rowName,colName] at hl hc
      have ne : b < r := by
        by_contra! h
        simp [Nat.sub_eq_zero_of_le h] at hl
      rw [show r-b = (r-1-b)+1 by omega,List.range'_1_concat,List.reverse_append,
        List.reverse_singleton,List.singleton_append,List.cons.injEq] at hl
      have ei : r = i+1 := by omega
      subst r
      exact .byRow (by omega) (ih (by omega) hu hl.2 hc)
    | col i =>
      simp only [List.filterMap_cons,rowName,colName] at hl hc
      have ne : u < v := by
        by_contra! h
        simp [Nat.sub_eq_zero_of_le h] at hc
      rw [show v-u = v-(u+1)+1 by omega,List.range'_succ,List.cons.injEq] at hc
      obtain ⟨rfl,ht⟩ := hc
      exact .byCol ne (ih hr ne hl ht)

end Weave
end Fourier.RectangleSchedule.UnitGrid
